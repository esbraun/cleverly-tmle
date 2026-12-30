"""The declared design of the two-fold single-split study (:mod:`tests.studies.two_fold`, X310).

Four parts.  The laws: each truth, table and exact curve against an independent computation.  The
instrument: each gate returns its verdict at a true value on either side of the margin and holds
its level at the margin, and the outcome table gives every state exactly one line.  The sizing:
the committed chances meet their floors, and a few of its simulations are drawn again.  The
driver: its plan, its fits on one draw of the fast cells and its reading of fabricated rows.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError
from cleverly.utils.quantiles import beta_quantile
from tests.studies import two_fold as study
from tests.studies import two_fold_laws as laws
from tests.studies import two_fold_package as package
from tests.studies import two_fold_run as run
from tests.studies import two_fold_sizing as sizing
from tests.unit._study_support import import_catboost

pytestmark = pytest.mark.xdist_group("two_fold_design")

#: The control draw of ``blip:cs`` that stopped the first launch.
CONSTANT_DRAW = 2_746

FAST: dict[str, Any] = {"sampler": study.gaussian, "resamples": 4_000}


# ------------------------------------------------------------------------------- the laws


def test_the_finite_law_s_is_the_present_law_moved_toward_even_odds() -> None:
    table, before = laws.TABLES["S"], laws.TABLES["present"]
    for name in ("G1", "P_L2", "G2"):
        np.testing.assert_allclose(table[name] - 0.5, 0.4 * (before[name] - 0.5))
    for name in ("C1", "C2"):
        np.testing.assert_allclose(1.0 - table[name], 0.4 * (1.0 - before[name]))
    np.testing.assert_array_equal(table["Q"], before["Q"])


def _finite_mean(law: str, arm: int) -> float:
    """``E[Y]`` under a static arm, by the g-formula written out."""
    t = laws.TABLES[law]
    total = 0.0
    for w, l2 in itertools.product(range(len(t["P_W"])), (0, 1)):
        p2 = t["P_L2"][w, arm]
        total += t["P_W"][w] * (p2 if l2 else 1.0 - p2) * t["Q"][w, arm, l2, arm]
    return float(total)


@pytest.mark.parametrize("law", ["S", "present"])
def test_the_finite_truths_are_the_g_formula(law: str) -> None:
    assert laws.finite_probabilities(law).sum() == pytest.approx(1.0, abs=1e-12)
    truth = dict(laws._truths("ltmle", law))
    always, never = _finite_mean(law, 1), _finite_mean(law, 0)
    np.testing.assert_allclose(list(truth.values()), [always, always - never], atol=1e-10)


def _static_curve(law: str, arm: int) -> np.ndarray:
    """The efficient curve of ``E[Y]`` under a static arm, by its sequential formula."""
    t = laws.TABLES[law]
    mean = _finite_mean(law, arm)
    expected = []
    for w, a1, c1, l2, a2, c2, y in laws.present.SUPPORT:
        q2 = [t["Q"][w, arm, level, arm] for level in (0, 1)]
        q1 = (1.0 - t["P_L2"][w, arm]) * q2[0] + t["P_L2"][w, arm] * q2[1]
        value = q1 - mean
        if a1 == arm and c1 == 1:
            g1, g2 = t["G1"][w], t["G2"][w, arm, l2]
            cumulative = (g1 if arm else 1.0 - g1) * t["C1"][w, arm]
            value += (q2[l2] - q1) / cumulative
            if a2 == arm and c2 == 1:
                cumulative *= (g2 if arm else 1.0 - g2) * t["C2"][w, arm, l2, arm]
                value += (y - q2[l2]) / cumulative
        expected.append(value)
    return np.array(expected)


@pytest.mark.parametrize("law", ["S", "present"])
def test_the_finite_static_curves_are_the_closed_form(law: str) -> None:
    always, never = _static_curve(law, 1), _static_curve(law, 0)
    for name, expected in zip(laws.STATIC_ESTIMANDS, (always, always - never), strict=True):
        np.testing.assert_allclose(laws._finite_curve(law, name), expected, atol=1e-10)


def test_the_continuous_conditionals_redraw_the_generator() -> None:
    """The copied conditionals give the generator's own frame from the generator's own seed."""
    n = 4_000
    frame, truth = make_longitudinal(n, seed=5, censoring=True, backend="pandas")
    rng = np.random.default_rng(5)
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    a1 = rng.binomial(1, laws.long_g1(w1, w2)).astype(float)
    c1 = rng.binomial(1, laws.long_c1(w1, a1))
    l2 = laws.long_l2_mean(w1, a1) + rng.standard_normal(n)
    a2 = rng.binomial(1, laws.long_g2(w2, a1, l2)).astype(float)
    c2 = rng.binomial(1, laws.long_c2(l2))
    y = rng.binomial(1, laws.long_q2(w1, w2, l2, a1, a2)).astype(float)
    kept = c1 == 1
    seen = kept & (c2 == 1)
    for name, values, rows in (("A1", a1, slice(None)), ("L2", l2, kept), ("A2", a2, kept),
                               ("Y", y, seen)):  # fmt: skip
        np.testing.assert_allclose(frame[name].to_numpy(float)[rows], values[rows], atol=1e-12)
    found = laws.truths(laws.CELLS["ltmle:ad"])
    for name in laws.STATIC_ESTIMANDS:
        assert found[name] == pytest.approx(truth[name], abs=1e-6)


def test_the_odds_tilt_truth_is_its_monte_carlo_mean() -> None:
    n = 400_000
    rng = np.random.default_rng(20261222)
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    noise = rng.standard_normal(n)
    means = []
    for delta in (laws.DELTA, 1.0):
        a1 = (rng.random(n) < laws.tilted(laws.long_g1(w1, w2), delta)).astype(float)
        l2 = laws.long_l2_mean(w1, a1) + noise
        a2 = (rng.random(n) < laws.tilted(laws.long_g2(w2, a1, l2), delta)).astype(float)
        means.append(laws.long_q2(w1, w2, l2, a1, a2))
    found = list(laws.truths(laws.CELLS["ipsi:ad"]).values())
    for value, sample in zip(found, (means[0], means[0] - means[1]), strict=True):
        assert abs(value - sample.mean()) < 4.0 * sample.std() / math.sqrt(n)


@pytest.mark.parametrize("name", laws.DECIDING)
def test_every_exact_curve_has_mean_zero_and_a_draws_scale(name: str) -> None:
    """``P_n D_0`` of a large sample is within 4 SDs of 0, and it is not a constant 0."""
    cell = laws.CELLS[name]
    small = pd.DataFrame([laws.oracle(cell, laws.draw(cell.law, 400 + i)) for i in range(60)])
    size = 100_000
    large = laws.oracle(cell, laws.draw(cell.law, 77, size))
    for estimand, value in large.items():
        spread = float(small[estimand].std())
        assert spread > 0.01
        assert abs(value) < 4.5 * spread * math.sqrt(laws.N / size), (estimand, value, spread)


def test_every_cell_is_declared_once_and_no_two_fits_share_a_seed() -> None:
    assert len(laws.CELLS) == 17
    assert set(study.LOOKS) == set(laws.DECIDING)
    assert set(study.LOOKS) | set(study.REPORTED) == set(laws.CELLS)
    roots = [*study.STREAMS.values(), study.READING_SEED, sizing.SIZING_SEED]
    assert len(set(roots)) == len(roots)
    keys = [
        study.seed(stream, cell, draw, folds, split)
        for stream in study.STREAMS
        for cell in laws.CELLS
        for draw in range(20)
        for folds, split in ((0, 0), *study.FITS, (10, 1), (2, run._REPEATED_SPLIT))
    ]
    # 31-bit seeds: 9,180 keys collide with probability about 0.02, and these do not.
    assert len(set(keys)) == len(keys)


# ----------------------------------------------------------------------------- the instrument


def _made(
    size: int,
    *,
    excess: float = 0.0,
    shift: float = 0.0,
    seed: int = 1,
    exploding: float = 0.0,
    estimands: int = 2,
    noise: float = 0.02,
) -> study.Draws:
    """Fabricated draws: ten folds N(0, 1) with SE 1; K folds add split noise and a shift."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((size, 1, estimands))
    psi, se, covered = {}, {}, {}
    for folds, splits in ((10, 1), (5, 1), (2, 5)):
        extra = 0.0 if folds == 10 else excess
        split = rng.standard_normal((size, splits, estimands)) * math.sqrt(extra + noise)
        psi[folds] = common + split + (0.0 if folds == 10 else shift)
        se[folds] = np.where(rng.random((size, splits, 1)) < exploding, 30.0, 1.0) * np.ones(
            estimands
        )
        covered[folds] = (np.abs(psi[folds]) <= 1.959964 * se[folds]).astype(float)
    return study.Draws(np.zeros(estimands), psi, se, covered)


@pytest.mark.parametrize(
    ("change", "gate", "verdict"),
    [
        ({}, "excess", "pass"),
        ({"excess": 0.10}, "excess", "defect"),
        ({"excess": 0.04}, "excess", "undetermined"),
        ({}, "shift", "pass"),
        ({"shift": 0.15}, "shift", "defect"),
        ({"shift": -0.15}, "shift", "defect"),
        ({"shift": 0.10}, "shift", "undetermined"),
        ({}, "blowup", "pass"),
    ],
)
def test_each_gate_reads_both_sides_of_its_margin(
    change: dict[str, float], gate: str, verdict: str
) -> None:
    look = study.read_look(_made(20_000, **change), 0.002, [3], **FAST)
    assert {look.gates[gate, 2], look.gates[gate, 5]} == {verdict}


def test_a_blow_up_is_a_defect() -> None:
    draws = _made(8_000)
    moved = np.random.default_rng(4).random((8_000, 5)) < 0.02
    psi = {**draws.psi, 2: draws.psi[2] + 8.0 * moved[..., None]}
    changed = study.Draws(draws.truth, psi, draws.se, draws.covered)
    assert study.blowup_verdict(changed, 2, 0.002) == "defect"
    assert study.blowup_verdict(changed, 5, 0.002) == "pass"


@pytest.mark.parametrize(("size", "share"), [(4_000, 0.0), (4_000, 0.002), (12_000, 0.0)])
def test_the_blow_up_test_holds_both_levels_at_the_margin(size: int, share: float) -> None:
    """The chance of either verdict at a true difference of the margin, summed over the counts.

    A score interval read at the same margin calls a defect at about twice its level when ten
    folds never blow up, which is why the test is exact.
    """
    p21 = share + study.BLOWUP_MARGIN
    tops = [int(stats.binom.isf(1e-5, size, p)) + 1 for p in (p21, share)]
    floors = [max(int(stats.binom.ppf(1e-5, size, p)) - 1, 0) for p in (p21, share)]
    for level in study.LEVELS:
        chance = {"pass": 0.0, "defect": 0.0}
        score = 0.0
        for b in range(floors[0], tops[0] + 1):
            for c in range(floors[1], tops[1] + 1):
                mass = stats.multinomial.pmf([b, c, size - b - c], size, [p21, share,
                                                                          1 - p21 - share])  # fmt: skip
                passes, fails = study.blowup_p_values(b, c, size)
                chance["pass"] += mass * (passes <= level)
                chance["defect"] += mass * (fails <= level)
                score += mass * (study._score(b, c, size) > stats.norm.isf(level))
        assert max(chance.values()) <= level + 5e-5
        if size == 4_000 and share == 0.0 and level == 0.002:
            assert score > 1.8 * level


def test_no_blow_up_at_all_passes_at_every_first_look() -> None:
    for first, last in study.LOOKS.values():
        assert study.blowup_p_values(0, 0, first)[0] <= study.LEVELS[0]
        assert study.blowup_p_values(0, 0, last)[0] <= study.LEVELS[1]
    assert study.blowup_p_values(0, 0, 1_000)[0] > study.LEVELS[0]


@pytest.mark.parametrize("exploding", [0.0, 0.002])
def test_the_excess_gate_holds_its_level_at_the_margin(exploding: float) -> None:
    """At a true excess of 0.04 in both estimands neither verdict exceeds 0.05 by chance.

    The level is 0.05 so that 1,500 looks can see it.  The second case explodes the standard error
    of 0.2% of the fits, which leaves ``z`` its rare extremes on the small side.
    """
    looks, level, size = 1_500, 0.05, 1_500
    counts = {"pass": 0, "defect": 0, "undetermined": 0}
    pool = _made(400_000, seed=8, exploding=exploding)
    # The excess of the pool itself is set to the margin, so that no Monte Carlo error enters.
    z = pool.z
    target = np.log(z[10].var(axis=(0, 1)) * (1.0 + study.EXCESS_MARGIN))
    scale = np.exp((target - np.log(z[2].var(axis=(0, 1)))) / 2.0)
    pool = study.Draws(pool.truth, {10: pool.psi[10], 2: pool.psi[2] * scale},
                       {k: pool.se[k] for k in (10, 2)},
                       {k: pool.covered[k] for k in (10, 2)})  # fmt: skip
    rng = np.random.default_rng(9)
    for look in range(looks):
        rows = rng.integers(400_000, size=size)
        part = study.Draws(pool.truth, *({k: v[rows] for k, v in side.items()}
                                         for side in (pool.psi, pool.se, pool.covered)))  # fmt: skip
        point, sampled = study._paired(part, 2, 10, study.gaussian, 1_000, [9, look])
        counts[study.excess_verdict(point.log_ratio, sampled.log_ratio, level)] += 1
    allowed = stats.binom.isf(1e-3, looks, level)
    assert counts["pass"] <= allowed, counts
    assert counts["defect"] <= allowed, counts
    assert counts["defect"] > 0, "the defect side never fires, so the check sees nothing"


def test_the_normal_limit_stands_in_for_the_bootstrap() -> None:
    """The sizing's sampler and the reading's agree on every spread and on the pass bound."""
    draws = sizing.pilot("tmle:ad")
    counts = np.random.default_rng(1).multinomial(4_000, np.full(300, 1 / 300))
    draws = study.Draws(draws.truth, draws.psi, draws.se, draws.covered, counts)
    found = [
        study._paired(draws, 2, 10, sampler, 20_000, [7])[1]
        for sampler in (study.bootstrap, study.gaussian)
    ]
    for name in ("log_ratio", "shift", "loss", "coverage"):
        one, two = (getattr(f, name) for f in found)
        np.testing.assert_allclose(one.std(axis=0), two.std(axis=0), rtol=0.05)
        bounds = [np.quantile(v, 0.992, axis=0) for v in (one, two)]
        np.testing.assert_allclose(bounds[0], bounds[1], atol=0.2 * one.std())


def test_counts_are_repeated_rows() -> None:
    """A sample held as counts reads as the same rows written out."""
    draws = sizing.pilot("ipsi:cs")
    counts = np.random.default_rng(2).multinomial(1_500, np.full(1_000, 1e-3))
    held = study.Draws(draws.truth, draws.psi, draws.se, draws.covered, counts)
    rows = np.repeat(np.arange(1_000), counts)
    parts = [{k: v[rows] for k, v in side.items()} for side in (draws.psi, draws.se, draws.covered)]
    written = study.Draws(draws.truth, parts[0], parts[1], parts[2])
    assert held.size == written.size == 1_500
    assert study.blowup_counts(held, 2) == study.blowup_counts(written, 2)
    assert study.withheld(held, 2)[0] == pytest.approx(study.withheld(written, 2)[0])
    one, two = (study._paired(d, 2, 10, study.gaussian, 10, [1])[0] for d in (held, written))
    for name in ("log_ratio", "shift", "loss", "coverage"):
        np.testing.assert_allclose(getattr(one, name), getattr(two, name), atol=1e-12)


def _interval(ratio: tuple[float, float], low: float) -> study.Interval99:
    return study.Interval99(sum(ratio) / 2, *ratio, low + 0.01, low, low + 0.02)


@pytest.mark.parametrize(
    ("ratio", "low", "ten", "reading"),
    [
        ((0.97, 1.03), 0.94, None, "calibrated"),
        ((1.03, 1.09), 0.94, None, "over_conservative"),
        ((0.91, 0.96), 0.93, None, "n_defect"),
        ((0.97, 1.03), 0.91, None, "n_defect"),
        ((0.91, 0.96), 0.93, "calibrated", "k_effect"),
        ((0.91, 0.96), 0.93, "over_conservative", "k_effect"),
        ((0.91, 0.96), 0.93, "n_defect", "n_defect"),
    ],
)
def test_the_calibration_table(
    ratio: tuple[float, float], low: float, ten: Any, reading: str
) -> None:
    assert study.calibration_reading(_interval(ratio, low), ten_folds=ten) == reading


def _states() -> list[study.CellState]:
    """Every distinct state of a cell that the outcome table can tell apart."""
    out = []
    for excess, blowup, shift, five in itertools.product(
        ("pass", "defect", "undetermined"), repeat=4
    ):
        due = "defect" in (excess, shift)
        for clause in ("covers", "under_covers", "undetermined") if due else (None,):
            for missing in (frozenset(), frozenset({2}), frozenset({10})):
                gates: dict[tuple[str, int], Any] = {
                    ("excess", 2): excess, ("blowup", 2): blowup, ("shift", 2): shift,
                    ("excess", 5): five, ("blowup", 5): "pass", ("shift", 5): "pass",
                }  # fmt: skip
                out.append(study.CellState(gates, clause, missing))  # type: ignore[arg-type]
    return out


def _expected(cells: tuple[study.CellState, ...]) -> str:
    """The plan's table written as one condition per line, each excluding the lines above."""
    two = [c.verdicts(2) for c in cells]
    main = [c for c, v in zip(cells, two, strict=True) if "defect" in (v["excess"], v["shift"])]
    under = any(v["blowup"] == "defect" for v in two) or any(
        c.clause == "under_covers" for c in main
    )
    unread = any(c.clause == "undetermined" for c in main)
    clean = all(v == "pass" for c in cells for k in (2, 5) for v in c.verdicts(k).values())
    lines = {
        "k_defect": under,
        "not_shown_to_cover": bool(main) and not under and unread,
        "k_sensitivity": bool(main) and not under and not unread,
        "undetermined": not main and not under and not clean,
        "no_k_defect": clean,
    }
    held = [line for line, holds in lines.items() if holds]
    assert len(held) == 1
    return held[0]


def test_every_state_of_an_estimator_has_exactly_one_line() -> None:
    states = _states()
    seen = set()
    for pair in itertools.product(states, states):
        found = study.outcome(pair)
        assert found.two_folds == _expected(pair)
        seen.add(found.two_folds)
        assert (found.extends is not None) == (found.two_folds == "no_k_defect")
    assert seen == {"k_defect", "not_shown_to_cover", "k_sensitivity", "undetermined",
                    "no_k_defect"}  # fmt: skip
    assert study.outcome(states[:1], design_bug=True).two_folds == "design_bug"


def test_a_side_reading_changes_the_licence_and_not_the_line() -> None:
    gates: dict[tuple[str, int], Any] = {(g, k): "pass" for g in study.GATES for k in (2, 5)}
    clean = study.CellState(gates)
    assert study.outcome([clean, clean]).extends == "at_least_2"
    assert study.outcome([clean, clean]).claims_n500
    found = study.outcome([clean, study.CellState(gates, reversed_folds=True)])
    assert (found.two_folds, found.extends) == ("no_k_defect", "measured_counts")
    found = study.outcome([clean, study.CellState(gates, calibration="n_defect")])
    assert found.two_folds == "no_k_defect"
    assert not found.claims_n500


def test_a_first_verdict_stands_and_a_cell_stops_only_when_every_gate_has_one() -> None:
    passed: dict[tuple[str, int], Any] = {(g, k): "pass" for g in study.GATES for k in (2, 5)}
    first = study.Look({**passed, ("excess", 2): "defect", ("shift", 5): "undetermined"},
                       "undetermined")  # fmt: skip
    last = study.Look({**passed, ("shift", 5): "defect"}, "covers")
    kept = study.keep_first(first, last)
    assert kept.gates["excess", 2] == "defect"
    assert kept.gates["shift", 5] == "defect"
    assert kept.clause == "covers"
    assert not study.settled(first)
    assert study.settled(study.Look(passed, None))
    assert not study.settled(study.Look({**passed, ("excess", 2): "defect"}, "undetermined"))
    assert study.settled(study.Look({**passed, ("excess", 2): "undetermined"}, None), folds=(5,))


def test_a_kept_defect_has_its_clause_read_on_every_draw() -> None:
    """A last look without the defect of the first still reads the clause, on all the draws."""
    passed: dict[tuple[str, int], Any] = {(g, k): "pass" for g in study.GATES for k in (2, 5)}
    first = study.Look({**passed, ("excess", 2): "defect"}, "undetermined")
    clean = _made(20_000)
    assert study.read_look(clean, 0.008, [3], **FAST).clause is None
    last = study.read_look(clean, 0.008, [3], due=study.clause_due(first), **FAST)
    assert last.gates["excess", 2] == "pass"
    kept = study.keep_first(first, last)
    assert (kept.gates["excess", 2], kept.clause) == ("defect", "covers")
    assert study.outcome([study.CellState(kept.gates, kept.clause)]).two_folds == "k_sensitivity"
    stopped = study.keep_first(first, study.Look({("excess", 5): "pass"}, None))
    assert stopped.clause == "undetermined"


@pytest.mark.parametrize(
    ("five", "two", "rejects"), [(0.0, 0.0, False), (0.04, 0.0, True), (-0.09, 0.0, True)]
)
def test_the_ordering_check_sees_a_reversal(five: float, two: float, rejects: bool) -> None:
    """At 20,000 draws: a five-fold variance 0.04 above the two-fold one, or 0.09 below ten's."""
    draws = _made(20_000, seed=6)
    psi = dict(draws.psi)
    psi[5] = psi[5] * math.sqrt(1.0 + five)
    psi[2] = psi[2] * math.sqrt(1.0 + two)
    if five < 0:
        psi[2] = psi[2] * math.sqrt(1.0 + five)
    changed = study.Draws(draws.truth, psi, draws.se, draws.covered)
    assert study.ordering_rejects(changed, [1], **FAST) is rejects


# -------------------------------------------------------------------------------- the sizing


def _committed() -> dict[str, Any]:
    return dict(json.loads((sizing.ARTIFACTS / "sizing.json").read_text()))


def test_the_whole_study_passes_a_right_method_with_the_declared_chance() -> None:
    """Every estimator, both cells of each, and every control together: at least 0.90."""
    found = _committed()
    assert found["simulations"] >= 400
    assert found["looks"] == {k: list(v) for k, v in study.LOOKS.items()}
    assert set(found["controls"]) == set(study.CONTROLS)
    assert min(found["controls"].values()) >= 0.95
    for excess in (0.0, 0.01, 0.02):
        assert found["family"][f"right, excess {excess:g}"]["with_controls"] >= sizing.FAMILY_FLOOR


def test_the_committed_chances_say_what_a_defect_would_read() -> None:
    """At a true excess of 0.08 no estimator reads clean, in any cell."""
    for entry in _committed()["estimators"]:
        if entry["scenario"] == "right, excess 0.08":
            assert entry["lines"].get("no_k_defect", 0.0) <= 0.02, entry["estimator"]


@pytest.mark.parametrize("estimator", ["ltmle", "ipsi"])
def test_a_few_simulations_agree_with_the_committed_chances(estimator: str) -> None:
    drawn = 12
    found = sizing._simulate_estimator((estimator, 2, drawn, study.LOOKS))
    committed = next(e for e in _committed()["estimators"]
                     if (e["estimator"], e["scenario"]) == (estimator, found["scenario"]))  # fmt: skip
    least = stats.binom.ppf(1e-4, drawn, committed["right"])
    assert found["right"] * drawn >= least


@pytest.mark.parametrize("name", ["excess tmle:cs", "blow-up tmle:cs", "shift ltmle:cs",
                                  "aa blip:cs", "exploding SE ipsi:cs"])  # fmt: skip
def test_a_control_returns_its_verdict_on_the_pilots_draws(name: str) -> None:
    assert sizing._control_chance((name, 3))[1] == 1.0


def test_an_unperturbed_pseudo_split_moves_no_gate() -> None:
    """The same construction with nothing added passes, so the added part is what a control reads."""
    source = sizing.pilot("tmle:cs")
    pool = study.deviation_pool(source)
    np.testing.assert_allclose((pool**2).mean(axis=0), 1.0)
    rng = np.random.default_rng(3)
    rows = rng.integers(len(source.psi[10]), size=14_000)
    pair = [{10: np.repeat(part[10][rows][:, :1], 2, axis=1)}
            for part in (source.psi, source.se, source.covered)]  # fmt: skip
    drawn = study.Draws(source.truth, pair[0], pair[1], pair[2])
    nothing = study.Control("tmle:cs", "excess", "defect", 14_000)
    made = study.pseudo_splits(nothing, drawn, pool, rng)
    assert study.read_control(nothing, made, [1], **FAST) == {"excess": "pass"}


# -------------------------------------------------------------------------------- the driver


def _args(**changes: Any) -> argparse.Namespace:
    base = {"stream": "gated", "cells": "cs", "look": 1, "reading": None, "draws": 0,
            "round": 1}  # fmt: skip
    return argparse.Namespace(**{**base, **changes})


@pytest.mark.study
def test_the_run_key_reads_the_laws_and_the_pilot_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """A change to a finite law or to the pilot rows, committed or not, changes the key."""
    import_catboost()
    answers = {"ls-files": "one", "status": ""}
    asked: list[tuple[str, ...]] = []

    def git(*args: str) -> str:
        asked.append(args)
        return answers.get(args[0], "x")

    monkeypatch.setattr(run.floor_run, "_git", git)
    monkeypatch.setattr(run.floor_run, "_tree_state", lambda: "")
    before = run._environment()
    answers["ls-files"] = "two"
    assert run._environment()["code"] != before["code"]
    answers["status"] = " M tests/discrete_law_blip.py"
    assert run._environment()["tree"] != before["tree"]
    assert all(args[-2:] == run._ALSO_READ for args in asked if args[0] in answers)
    root = Path(run.__file__).resolve().parents[2]
    read = {path for pattern in run._ALSO_READ for path in root.glob(pattern)}
    assert {
        Path(module.__file__ or "") for module in (laws.finite_blip, laws.present, laws.ipsi)
    } < read
    assert sizing.PILOT.parent in read


def test_the_driver_plans_the_declared_draws(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = {"code": {"src": "a"}}
    monkeypatch.setattr(run, "_environment", lambda: environment)
    assert run.plan(_args()) == [
        (f"{e}:cs", 0, 12_000, (10, 5, 2)) for e in laws.ESTIMATORS
    ]  # fmt: skip
    control = {name: stop for name, _, stop, _ in run.plan(_args(stream="control", cells="all"))}
    for name, declared in study.CONTROLS.items():
        assert control[declared.cell] >= declared.draws, name
    reading = tmp_path / "reading.json"
    cells = {f"{e}:cs": {"next_folds": []} for e in laws.ESTIMATORS}
    cells["sdr:cs"] = {"next_folds": [10, 5]}
    found = {"cells": cells, "outcomes": {}, "environment": environment}
    reading.write_text(json.dumps({**found, "instrument_holds": True}))
    assert run.plan(_args(look=2, reading=reading)) == [("sdr:cs", 12_000, 48_000, (10, 5))]
    reading.write_text(json.dumps({**found, "instrument_holds": False}))
    for stage in ({"look": 2}, {"stream": "conditional"}):
        with pytest.raises(SystemExit, match="controls do not all"):
            run.plan(_args(reading=reading, **stage))
    other = {**found, "environment": {"code": {"src": "b"}}, "instrument_holds": True}
    reading.write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="another commit"):
        run.plan(_args(look=2, reading=reading))
    with pytest.raises(SystemExit, match="needs --reading"):
        run.plan(_args(look=2))
    with pytest.raises(SystemExit, match="only a smoke"):
        run.plan(_args(draws=5))


@pytest.mark.parametrize("name", [n for n, c in laws.CELLS.items() if c.arm != "ad"])
def test_the_driver_fits_a_draw_of_every_fast_cell(name: str) -> None:
    """One draw: every fit realizes its fold count and is close to the truth or withheld."""
    rows = pd.DataFrame(run.draw_rows("smoke", name, 0, (10, 5, 2)))
    assert (rows["error"] == "").all(), rows["error"].unique()
    np.testing.assert_array_equal(rows["realized"], rows["folds"])
    fits = rows[["folds", "split"]].drop_duplicates()
    assert sorted(map(tuple, fits.to_numpy())) == sorted(study.FITS)
    drawn = study.from_rows(rows, list(laws.truths(laws.CELLS[name])))
    for folds in (10, 5, 2):
        found = np.abs(drawn.z[folds])
        assert (found[np.isfinite(found)] < 6.0).all()


def test_a_sample_that_cannot_be_split_is_a_failed_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pilot's draw 31 of ``blip:ad`` leaves one member of a class to a training half."""
    seeds = {0: 795595086, 2: 1453534123}
    monkeypatch.setattr(study, "seed", lambda stream, cell, draw, folds=0, split=0: seeds[folds])
    monkeypatch.setattr(study, "FITS", ((2, 0),))
    rows = pd.DataFrame(run.draw_rows("smoke", "blip:ad", 31, (2,)))
    assert rows["error"].str.contains("cannot cross-fit: the rarer class").all()
    assert rows["se"].isna().all()
    assert rows["expected"].all()


def test_a_sample_the_library_refuses_is_a_failed_fit() -> None:
    """A control draw of ``blip:cs`` on which one arm's followers hold one outcome value."""
    rows = pd.DataFrame(run.draw_rows("control", "blip:cs", CONSTANT_DRAW, ()))
    failed = rows[rows["error"] != ""]
    assert failed["error"].str.contains("CapabilityError: at node 1").all()
    assert len(failed)
    assert rows["expected"].all()


def test_round_two_draws_tmle_alone_on_its_own_seeds(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = {"code": {"src": "a"}}
    monkeypatch.setattr(run, "_environment", lambda: environment)
    again = functools.partial(_args, round=2, cells="all")
    every = (10, 5, 2)
    assert run.plan(again()) == [("tmle:cs", 0, 12_000, every), ("tmle:ad", 0, 5_000, every)]
    assert run.plan(again(stream="control")) == [
        ("tmle:cs", 0, 14_000, (10,)),
        ("tmle:ad", 0, 6_000, (10,)),
    ]
    assert {c.cell for c in study.controls_of(2).values()} == set(study.ROUND_TWO)
    assert len(study.controls_of(2)) == 7
    assert study.controls_of(1) == study.CONTROLS
    for stream in ("reported", "conditional", "smoke"):
        with pytest.raises(SystemExit, match="round 2 has no"):
            run.plan(again(stream=stream))
    with pytest.raises(SystemExit, match="not cells of"):
        run.plan(again(cells="ltmle:cs"))
    reading = tmp_path / "reading.json"
    found = {
        "cells": {"tmle:ad": {"next_folds": [10, 5]}},
        "environment": environment,
        "instrument_holds": True,
    }
    second = functools.partial(again, cells="tmle:ad", look=2, reading=reading)
    reading.write_text(json.dumps(found))
    with pytest.raises(SystemExit, match="another round"):
        run.plan(second())
    reading.write_text(json.dumps({**found, "round": 2}))
    assert run.plan(second()) == [("tmle:ad", 5_000, 40_000, (10, 5))]
    with pytest.raises(SystemExit, match="another round"):
        run.plan(second(round=1))
    # Both the data and the partition of every fit are new.
    monkeypatch.setattr(laws, "fit", lambda cell, frame, folds, seed, repeats: seed)
    monkeypatch.setattr(laws, "realized_folds", lambda result: 0)
    monkeypatch.setattr(laws, "finite_shares", lambda *args: {})
    monkeypatch.setattr(
        laws,
        "readings",
        lambda cell, seed: [
            {"estimand": e, "psi": seed, "se": 1.0, "lo": 0.0, "hi": 0.0} for e in laws.truths(cell)
        ],
    )
    for stream in ("gated", "control"):
        first, other = (
            pd.DataFrame(run.draw_rows(stream, "tmle:cs", 0, every, number)) for number in (1, 2)
        )
        assert first["oracle"].iloc[0] != other["oracle"].iloc[0]
        assert not set(first["psi"]) & set(other["psi"])


@pytest.mark.study
@pytest.mark.parametrize("number", [1, 2])
def test_the_draw_command_writes_the_round_it_was_given(
    number: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows, the run key and the default come from the command itself."""
    import_catboost()
    monkeypatch.setattr(run, "refusals", lambda *args: [])
    monkeypatch.setattr(run, "thread_refusals", list)
    monkeypatch.setattr(run.floor_run, "_tree_state", lambda: "")
    monkeypatch.setattr(run, "outside", lambda path, name: Path(path))
    monkeypatch.setitem(study.LOOKS, "tmle:cs", (2, 4))
    chosen = [] if number == 1 else ["--round", "2"]
    run.main(["draw", *chosen, "--cells", "tmle:cs", "--output", str(tmp_path), "--jobs", "1"])
    key = json.loads((tmp_path / "run.json").read_text())["key"]
    assert (key["round"], run.round_of(key)) == (number, number)
    (chunk,) = (tmp_path / "chunks").iterdir()
    rows = [r for d in range(2) for r in run.draw_rows("gated", "tmle:cs", d, (10, 5, 2), number)]
    pd.testing.assert_frame_equal(
        pd.read_parquet(chunk).drop(columns="seconds"), pd.DataFrame(rows).drop(columns="seconds")
    )


@pytest.mark.usefixtures("quick")
def test_a_reading_of_round_two_from_files(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its controls are those on its own cells, and no reading holds both rounds."""
    here = {"code": {"src": "a"}, "tree": "", "libraries": {}, "lock": "l"}
    monkeypatch.setattr(run, "_environment", lambda: here)

    def write(stream: str, parts: list[pd.DataFrame], **changes: Any) -> Path:
        directory = tmp_path / f"{stream}-{len(list(tmp_path.iterdir()))}"
        (directory / "chunks").mkdir(parents=True)
        for index, part in enumerate(parts):
            part.to_parquet(directory / "chunks" / f"{index}.parquet")
        key = {"stream": stream, "smoke": False, **here, **changes}
        (directory / "run.json").write_text(json.dumps({"key": key}))
        (directory / "done.json").write_text("{}")
        return directory

    def read(*inputs: Path) -> dict[str, Any]:
        output = tmp_path / "out"
        run.read(argparse.Namespace(inputs=list(inputs), output=output, accept_error=[]))
        return dict(json.loads((output / "reading.json").read_text()))

    control = write("control", [
        _fabricated(name, most, 0.0, seed=40 + i, fits=study.CONTROL_FITS)
        for i, (name, most) in enumerate((("tmle:cs", 14_000), ("tmle:ad", 6_000)))
    ], round=2)  # fmt: skip
    cells = [_fabricated(name, 3_000, 0.0, seed=60 + i) for i, name in enumerate(study.ROUND_TWO)]
    gated = write("gated", cells, round=2)
    found = read(control, gated)
    assert found["round"] == 2
    assert package.contradictions(found) == []
    assert (found["controls_missing"], found["instrument_holds"]) == ([], True)
    assert {name: line["two_folds"] for name, line in found["outcomes"].items()} == {
        "tmle": "no_k_defect"
    }
    # The adaptive cell goes on to the last look of round 2, and to no other.
    monkeypatch.setitem(study.LAST_LOOK_TWO, "tmle:ad", 9_000)
    more = _fabricated("tmle:ad", 9_000, 0.04)
    found = read(control, write("gated", [cells[0], more], round=2))
    assert found["cells"]["tmle:ad"]["draws"] == {"10": 9_000, "5": 9_000, "2": 9_000}
    with pytest.raises(SystemExit, match="every fit of draws"):
        read(control, write("gated", [cells[0], more[more["draw"] < 6_000]], round=2))
    with pytest.raises(SystemExit, match="past the declared 6000"):
        read(write("gated", [cells[0], more]))
    held = read(gated)
    assert len(held["controls_missing"]) == 7
    assert held["outcomes"] == {}
    first = write("gated", cells)
    with pytest.raises(SystemExit, match="both rounds"):
        read(control, first)
    assert "round" not in read(first)


def test_an_unexpected_error_is_kept_and_never_read(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bug on one draw does not end the run, and ``read`` refuses it; one on every draw does."""
    fit, calls = laws.fit, itertools.count()

    def sometimes(*args: Any) -> Any:
        if next(calls) == 3:
            raise TypeError("a bug")
        return fit(*args)

    monkeypatch.setattr(laws, "fit", sometimes)
    monkeypatch.setattr(run, "_environment", lambda: {})
    (tmp_path / "chunks").mkdir()
    task = (str(tmp_path), "smoke", "tmle:cs", 0, 2, (10, 5, 2), 1)
    name, _, errors = run._chunk(task)
    assert errors == ["TypeError: a bug"]
    assert run._chunk(task) == (name, 0.0, errors)
    rows = pd.read_parquet(tmp_path / "chunks" / name)
    assert (~rows["expected"]).sum() == 1
    same = dict.fromkeys(("code", "tree", "libraries", "lock"), "")
    monkeypatch.setattr(run, "_environment", lambda: same)
    key = {"stream": "gated", "smoke": False, **same}
    (tmp_path / "run.json").write_text(json.dumps({"key": key}))
    (tmp_path / "done.json").write_text("{}")
    with pytest.raises(SystemExit, match=r"no sample explains: .'TypeError: a bug'"):
        run._load([tmp_path])

    with pytest.raises(SystemExit, match="no row holds"):
        run._load([tmp_path], ["TypeError: a bug", "stale"])
    rows, _ = run._load([tmp_path], ["TypeError: a bug"])
    assert run._failures(rows) == {"k2 TypeError: a bug": 1}

    def exhausted(*args: Any) -> Any:
        raise MemoryError

    monkeypatch.setattr(laws, "fit", exhausted)
    with pytest.raises(MemoryError):
        run._chunk((*task[:3], 2, 4, *task[5:]))
    assert len(list((tmp_path / "chunks").iterdir())) == 1

    def never(*args: Any) -> Any:
        raise CapabilityError("a refused configuration")

    monkeypatch.setattr(laws, "fit", never)
    with pytest.raises(RuntimeError, match=r"every fit of .* failed"):
        run._chunk((*task[:3], 2, 4, *task[5:]))


def _fabricated(
    name: str,
    stop: int,
    excess: float,
    start: int = 0,
    fits: Any = study.FITS,
    seed: int = 21,
) -> pd.DataFrame:
    """The rows of a cell with N(0, 1) errors, a unit SE and ``excess`` at two folds.

    A second ten-fold split has the noise that two fits of one sample differ by.
    """
    names = list(laws.truths(laws.CELLS[name]))
    made = _made(stop, excess=excess, seed=seed, estimands=len(names), noise=0.005)
    psi10 = made.psi[10] + np.random.default_rng(seed + 1).standard_normal(
        (stop, 2, len(names))
    ) * [[0.0], [0.1]]
    psi = {**made.psi, 10: psi10}
    out = []
    for folds, split in fits:
        for j, estimand in enumerate(names):
            values = psi[folds][start:, min(split, psi[folds].shape[1] - 1), j]
            out.append(pd.DataFrame({
                "cell": name, "draw": np.arange(start, stop), "folds": folds, "split": split,
                "estimand": estimand, "psi": values, "se": 1.0, "lo": values - 1.96,
                "hi": values + 1.96, "truth": 0.0, "oracle": 0.0, "realized": folds, "error": "", "expected": True,
                "seconds": 0.1, "described": "", "repeats": 1,
            }))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def _refuse(rows: pd.DataFrame, where: Any) -> pd.DataFrame:
    """Turn the fits of the rows ``where`` into refused samples, in place."""
    rows.loc[where, ["psi", "se", "lo", "hi"]] = np.nan
    rows.loc[where, "error"] = "CapabilityError: refused"
    return rows


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reading with the normal stand-in for the bootstrap and small looks."""
    read_quickly(monkeypatch)


def read_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the ``quick`` fixture patches."""
    for function in (
        study.read_look, study.read_control, study.calibration, study.ordering_rejects,
        study.fold_ordering,
    ):  # fmt: skip
        monkeypatch.setitem(function.__kwdefaults__, "sampler", study.gaussian)
        monkeypatch.setitem(function.__kwdefaults__, "resamples", 2_000)
    for name in study.LOOKS:
        monkeypatch.setitem(study.LOOKS, name, (3_000, 6_000))
    for name in study.REPORTED:
        monkeypatch.setitem(study.REPORTED, name, 500)


@pytest.mark.usefixtures("quick")
def test_the_reading_stops_a_clean_cell_and_sends_an_open_one_on() -> None:
    clean = run.read_cell("tmle:cs", _fabricated("tmle:cs", 3_000, 0.0), stopped=False)
    assert clean["done"]
    assert clean["next_folds"] == []
    assert clean["worst_calibration"] == "calibrated"
    assert study.outcome([run.cell_state(clean)]).two_folds == "no_k_defect"
    opening = _fabricated("tmle:cs", 6_000, 0.04)
    first = run.read_cell("tmle:cs", opening[opening["draw"] < 3_000], stopped=False)
    assert first["next_folds"] == [10, 5, 2]
    last = run.read_cell("tmle:cs", opening, stopped=False)
    assert last["done"]
    assert last["draws"] == {"10": 6_000, "5": 6_000, "2": 6_000}
    # An estimator already on ``k_defect`` goes on at ten and five folds only.
    stopped = run.read_cell("tmle:cs", opening[opening["draw"] < 3_000], stopped=True)
    assert stopped["next_folds"] == [10, 5]
    rest = opening[(opening["draw"] < 3_000) | (opening["folds"] != 2)]
    stopped = run.read_cell("tmle:cs", rest, stopped=True)
    assert stopped["draws"] == {"10": 6_000, "5": 6_000, "2": 3_000}
    with pytest.raises(SystemExit, match="drawn again"):
        run.read_cell("tmle:cs", _fabricated("tmle:cs", 6_000, 0.0), stopped=False)


@pytest.mark.usefixtures("quick")
def test_the_reading_of_a_kept_defect_uses_every_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first look finds a defect and leaves the clause open; the draws after it are clean."""
    monkeypatch.setitem(study.LOOKS, "tmle:cs", (3_000, 12_000))
    rows = pd.concat([_fabricated("tmle:cs", 3_000, 0.11),
                      _fabricated("tmle:cs", 12_000, 0.0, start=3_000)])  # fmt: skip
    found = run.read_cell("tmle:cs", rows, stopped=False)
    first, last = found["looks"]
    assert (first["gates"]["excess k2"], first["clause"]) == ("defect", "undetermined")
    assert last["gates"]["excess k2"] != "defect"
    assert (found["gates"]["excess k2"], found["clause"]) == ("defect", "covers")


def test_the_sizing_reads_the_clause_of_a_kept_defect(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    passed: dict[tuple[str, int], Any] = {(g, k): "pass" for g in study.GATES for k in (2, 5)}

    def read_look(*args: Any, due: bool = False, **options: Any) -> study.Look:
        asked.append(due)
        if len(asked) == 1:
            return study.Look({**passed, ("excess", 2): "defect"}, "undetermined")
        return study.Look(passed, "covers" if due else None)

    monkeypatch.setattr(study, "read_look", read_look)
    state = sizing.simulate_cell("tmle:cs", sizing.pilot("tmle:cs"), (300, 600), [1])[0]
    assert asked == [False, True]
    assert (state.gates["excess", 2], state.clause) == ("defect", "covers")


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("missing", ["draw == 17", "folds == 2 and split >= 3", "folds == 5",
                                     "folds == 10 and draw == 5"])  # fmt: skip
def test_the_reading_refuses_a_missing_fit(missing: str) -> None:
    rows = _fabricated("tmle:cs", 3_000, 0.0)
    with pytest.raises(SystemExit, match="does not hold every fit"):
        run.read_cell("tmle:cs", rows.query(f"not ({missing})"), stopped=False)
    rows.loc[rows["folds"] == 2, "se"] = np.nan
    with pytest.raises(SystemExit, match="design bug"):
        run.read_cell("tmle:cs", rows, stopped=False)


def test_the_blow_up_grid_misses_less_than_its_allowance() -> None:
    """The largest tail inside the set, on the 41 points and on a fine grid."""
    b, c, size = 130, 5, 20_000
    error = min(study.LEVELS) / 50.0
    low = beta_quantile(error / 2, c, size - c + 1)
    high = beta_quantile(1.0 - error / 2, c + 1, size - c)
    observed = study._score(b, c, size)
    counts = np.arange(400)
    table = study._score(counts[None, :], np.arange(80)[:, None], size)
    at_least = (table < observed - 1e-9).sum(axis=1)
    tails = [
        stats.binom.pmf(np.arange(80), size, p)
        @ stats.binom.sf(at_least - 1, size - np.arange(80), (p + study.BLOWUP_MARGIN) / (1.0 - p))
        for p in np.linspace(low, high, 1_201)
    ]
    miss = max(tails) + error - study.blowup_p_values(b, c, size)[1]
    assert 1e-5 < miss < error


@pytest.mark.usefixtures("quick")
def test_a_whole_reading_from_files(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control, gated, reported and conditional inputs through the ``read`` stage."""
    here = {"code": {"src": "a"}, "tree": "", "libraries": {}, "lock": "l"}
    monkeypatch.setattr(run, "_environment", lambda: here)

    def write(stream: str, parts: list[pd.DataFrame], **changes: Any) -> Any:
        directory = tmp_path / f"{stream}-{len(list(tmp_path.iterdir()))}"
        (directory / "chunks").mkdir(parents=True)
        for index, part in enumerate(parts):
            part.to_parquet(directory / "chunks" / f"{index}.parquet")
        key = {"stream": stream, "smoke": False, **here, **changes}
        (directory / "run.json").write_text(json.dumps({"key": key}))
        (directory / "done.json").write_text("{}")
        return directory

    def read(*inputs: Any) -> dict[str, Any]:
        output = tmp_path / "out"
        run.read(argparse.Namespace(inputs=list(inputs), output=output, accept_error=[]))
        return dict(json.loads((output / "reading.json").read_text()))

    cells = list(dict.fromkeys(c.cell for c in study.CONTROLS.values()))

    def controls(excess: float, refused: float = 0.0) -> Any:
        parts = [
            _fabricated(name, run._last_draw("control", name), excess if name == "sdr:present" else 0.0, seed=40 + i,
                        fits=[fit[:2] for fit in run._fits("control", (), name)])
            for i, name in enumerate(cells)
        ]  # fmt: skip
        blip = parts[cells.index("blip:cs")]
        _refuse(blip, blip["draw"] < refused * 14_000)
        # Withheld standard errors are not failed fits: the present law has many.
        present = parts[cells.index("sdr:present")]
        present.loc[present["draw"] % 10 == 0, ["se", "lo", "hi"]] = np.nan
        return write("control", parts)

    control = controls(0.10, refused=0.005)
    gated = write("gated", [
        _fabricated(name, 3_000, 0.25 if name == "sdr:cs" else 0.0, seed=60 + i)
        for i, name in enumerate(study.LOOKS)
    ])  # fmt: skip
    reported = write("reported", [_fabricated(n, 500, 0.0) for n in study.REPORTED])
    same = 60 + list(study.LOOKS).index("sdr:cs")
    repeated = _fabricated("sdr:cs", 3_000, 0.0, fits=[(2, 0)], seed=same).assign(
        split=11, repeats=study.CONDITIONAL_REPEATS
    )
    found = read(control, gated, reported, write("conditional", [repeated]))
    assert found["instrument_holds"], found["controls"]
    assert found["controls"]["aa blip:cs"]["failures"] == {"k10 CapabilityError: refused": 70}
    assert found["controls"]["real two folds sdr:present"]["withheld"]["2"] == pytest.approx(0.1)
    assert found["conditional"]["sdr:cs"]["clean"], found["conditional"]
    lines = {estimator: line["two_folds"] for estimator, line in found["outcomes"].items()}
    assert lines == {**dict.fromkeys(laws.ESTIMATORS, "no_k_defect"), "sdr": "k_defect"}
    assert set(found["reported"]) == set(study.REPORTED)
    assert set(found["conditional"]) == {"sdr:cs"}
    assert run.plan(_args(stream="conditional", reading=tmp_path / "out" / "reading.json")) == [
        ("sdr:cs", 0, 3_000, (2,))
    ]
    # Refused samples above 1% spoil a control and a repeated fit, whatever their gates say.
    held = read(controls(0.10, refused=0.04))
    assert not held["controls"]["aa blip:cs"]["as_declared"]
    assert set(held["controls"]["aa blip:cs"]["verdicts"].values()) == {"pass"}
    spoiled = _refuse(repeated.copy(), repeated["draw"] < 120)
    held = read(control, gated, write("conditional", [spoiled]))
    assert held["conditional"]["sdr:cs"]["withheld"]["2"]["above"]
    assert not held["conditional"]["sdr:cs"]["clean"]
    # Without a control, or with one that fails, no outcome is written.
    held = read(gated)
    assert (held["instrument_holds"], held["outcomes"]) == (False, {})
    held = read(controls(0.0), gated, write("conditional", [repeated]))
    assert held["controls_missing"] == []
    assert not held["controls"]["real two folds sdr:present"]["as_declared"]
    assert (held["instrument_holds"], held["outcomes"], held["conditional"]) == (False, {}, {})
    with pytest.raises(SystemExit, match="fit twice"):
        read(control, control)
    with pytest.raises(SystemExit, match="different code"):
        read(control, write("gated", [], code={"src": "b"}))
    monkeypatch.setattr(run, "_environment", lambda: {**here, "code": {"src": "c"}})
    with pytest.raises(SystemExit, match="not the one that drew"):
        read(control)
