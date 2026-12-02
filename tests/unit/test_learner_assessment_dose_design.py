"""The declared design of the X130 Part B study (``learner-assessment-dose``), before any run.

The design was declared before the run (X130 plan-B rev B4, section 5); the declared run used
``b7003652`` and its artifacts are committed. This module pins its counts, cells and seeds,
checks each rule of :mod:`tests.studies._learner_assessment_dose_rules` on synthetic numbers with
a witness that it can fail, recomputes from the declared pilots the pass probabilities of the
family table, the tail-index warning's rates and the balance levels the docs quote, and binds
every committed property truth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tests.studies import _learner_assessment_dose_cells as cells
from tests.studies import _learner_assessment_dose_laws as laws
from tests.studies import _learner_assessment_dose_rules as rules
from tests.studies import learner_assessment_dose as study
from tests.studies import learner_assessment_dose_properties as properties
from tests.studies.evidence.seeds import stream_seed

pytestmark = pytest.mark.xdist_group("learner_assessment_dose_design")

# ---- counts, budget and cells -----------------------------------------------------------------


def test_the_counts_are_the_plans() -> None:
    assert dict(study.COVERAGE_SETS) == {"Q-ok": 200, "Q-drop": 200}
    assert dict(study.BALANCE_SETS) == {"Q-ratio-ok": 200, "Q-ratio-mis": 200, "Q-ratio-int": 200}
    assert set(study.ORACLE_SETS.values()) == {1_000}
    assert set(study.ORACLE_SETS) == {
        (law, t) for law in ("D1", "D1-C") for t in ("coverage", "balance")
    }
    assert set(study.LADDER_SETS.values()) == {200}
    assert set(study.LADDER_SETS) == {"Q-ok", "Q-ins", "Q-ok-C", "Q-ins-C", "Q-ok-M", "Q-ins-M"}
    assert dict(study.DRIFT_SETS) == {"Q-ok": 200, "Q-slow": 200}
    assert set(study.STATUS_DRAWS.values()) == {2_000}
    assert len(study.STATUS_DRAWS) == 11
    assert ("Q-slow", 4_000) in study.STATUS_DRAWS
    assert cells.LADDER == (0.7, 0.2005)
    assert cells.LADDER_REFITS == 120
    assert cells.SE_SCALE == 0.8
    assert study.N == 1_000
    assert study.PRIMARY_REPLICATES == 1_000
    assert study.STUDY.publication_policy == "reporting"
    assert properties.FAILURE_BOUND == 0.0


def test_the_budget_table_recomputes() -> None:
    """Plan-B 5.4's fit counts: about 296,000, with Q-ok-M's printed drift beside them."""
    direct = sum(study.STATUS_DRAWS.values())
    assert direct == 22_000
    fitted = sum(study.COVERAGE_SETS.values()) + sum(study.BALANCE_SETS.values())
    assert fitted == 1_000
    refits = 0
    for pipeline, total in study.LADDER_SETS.items():
        refits += total * len(study.rungs_of(pipeline)) * cells.LADDER_REFITS
    assert refits == 96_000 + 48_000 + 96_000
    drift = sum(study.DRIFT_SETS.values()) * 80
    assert drift == 32_000
    total = direct + study.PRIMARY_REPLICATES + fitted + refits + drift
    assert total == 296_000
    # B5 prints Q-ok-M's drift from its ladder data sets: up to 80 cheap in-sample refits each.
    assert study.LADDER_SETS["Q-ok-M"] * 80 == 16_000


#: CPU-seconds per data set, measured by the property smoke (``--property-smoke``, one process
#: per key, ``OMP_NUM_THREADS=1``) on a 4-core cloud container (Intel Xeon at 2.1 GHz). A ladder
#: key runs every rung of its pipeline; Q-ok-M's key includes its drift and overfit-gap readings
#: (B5), about 0.5 CPU-h over its 200 data sets. The M3 confirmation's 0.7-rung keys read about
#: 110 s on Q-ok and Q-ok-C and 25 s on the in-sample pipelines, in line with these.
MEASURED_KEY_SECONDS = {
    (study.LADDER_FAMILY, "Q-ok"): 180.0,
    (study.LADDER_FAMILY, "Q-ins"): 36.0,
    (study.LADDER_FAMILY, "Q-ok-C"): 108.0,
    (study.LADDER_FAMILY, "Q-ins-C"): 28.0,
    (study.LADDER_FAMILY, "Q-ok-M"): 24.0,
    (study.LADDER_FAMILY, "Q-ins-M"): 33.0,
    (study.DRIFT_FAMILY, "Q-ok"): 64.0,
    (study.DRIFT_FAMILY, "Q-slow"): 18.0,
}
#: One direct draw of every n = 1,000 status pipeline, summed, and one Q-slow draw at n = 4,000.
MEASURED_DIRECT_SECONDS = {1_000: 6.3, 4_000: 2.4}
#: The coverage, balance and oracle families and the primary phase together, in CPU-hours.
MEASURED_OTHER_HOURS = 0.7


def test_the_measured_budget_is_about_33_cpu_hours() -> None:
    """The declared run's CPU-hours from the measured rates: about 33 (ladder 22.7, drift 4.6,
    direct 4.8, the rest 0.7), so two or three shards of a cloud run."""
    sets = {**study.LADDER_SETS}
    seconds = sum(
        MEASURED_KEY_SECONDS[(family, pipeline)] * total
        for family, counts in ((study.LADDER_FAMILY, sets), (study.DRIFT_FAMILY, study.DRIFT_SETS))
        for pipeline, total in counts.items()
    )
    ladder = sum(MEASURED_KEY_SECONDS[(study.LADDER_FAMILY, p)] * t for p, t in sets.items())
    assert round(ladder / 3600, 1) == 22.7
    direct = 2_000 * (MEASURED_DIRECT_SECONDS[1_000] + MEASURED_DIRECT_SECONDS[4_000])
    hours = (seconds + direct) / 3600 + MEASURED_OTHER_HOURS
    assert 32.0 < hours < 34.0, hours
    assert {pipeline for family, pipeline in MEASURED_KEY_SECONDS} == (
        set(study.LADDER_SETS) | set(study.DRIFT_SETS)
    )


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    keys = properties.payloads()
    written = {cell for key in keys for cell in properties._cells_of(key)}
    declared = {
        f"{family}/{cell}" for family, names in study.PROPERTY_CELLS.items() for cell in names
    }
    assert written == declared
    assert len(keys) == (
        sum(study.COVERAGE_SETS.values())
        + sum(study.BALANCE_SETS.values())
        + sum(study.ORACLE_SETS.values())
        + sum(study.LADDER_SETS.values())
        + sum(study.DRIFT_SETS.values())
        + sum(study.STATUS_DRAWS.values())
    )


def test_seeds_are_distinct_across_families_and_sets() -> None:
    keys = properties.payloads()
    seeds = [study.sample_seed(k[0], k[1], k[2]) for k in keys]
    assert len(set(seeds)) == len(seeds)


def test_each_family_draws_its_data_set_from_the_seed_function(monkeypatch: Any) -> None:
    # The distinctness above reads ``sample_seed``; this binds it to the draw each key makes.
    for family in (
        study.COVERAGE_FAMILY,
        study.BALANCE_FAMILY,
        study.LADDER_FAMILY,
        study.DRIFT_FAMILY,
        study.STATUS_FAMILY,
    ):
        key = next(k for k in properties.payloads() if k[0] == family)
        pipeline, n = key[1], study.N
        if family == study.STATUS_FAMILY:
            pipeline, size = key[1].split("/")
            n = int(size)
        expected = laws.draw_law(
            laws.PIPELINES[pipeline].law, n, study.sample_seed(family, pipeline, key[2], n)
        )
        pd.testing.assert_frame_equal(properties._draw(key), expected)
    seen: list[int] = []
    monkeypatch.setattr(cells, "oracle_coverage", lambda law, n, seed, draw: seen.append(seed))
    monkeypatch.setattr(cells, "oracle_balance", lambda law, n, seed: seen.append(seed))
    study.oracle_set("D1", "coverage", 3)
    study.oracle_set("D1-C", "balance", 4)
    assert seen == [
        study.sample_seed(study.ORACLE_FAMILY, "D1/coverage", 3),
        study.sample_seed(study.ORACLE_FAMILY, "D1-C/balance", 4),
    ]


def test_the_smoke_stream_never_fits_a_declared_data_set() -> None:
    declared = {study.sample_seed(k[0], k[1], k[2]) for k in properties.payloads()}
    smoke = properties.payloads(scale=0.01, stream=study.SMOKE)
    assert all(k[4] == study.SMOKE for k in smoke)
    assert not declared & {study.sample_seed(k[0], k[1], k[2], stream=k[4]) for k in smoke}


def test_every_rule_writes_on_a_declared_cell() -> None:
    declared = {(family, cell) for family, names in study.PROPERTY_CELLS.items() for cell in names}
    assert set(properties.RULE_CELLS.values()) <= declared
    gates = {"G1", "G2", "G3", "G4", "G5", "G5'", "G6", "G7", "G8", "G9"}
    controls = {f"C{k}" for k in range(1, 7)}
    assert set(properties.RULE_CELLS) == gates | controls


# ---- the laws -----------------------------------------------------------------------------------


def test_the_truths_are_the_plans_and_the_laws_reproduce_them() -> None:
    assert laws.truth("D1") == pytest.approx(1.60025, abs=1e-12)
    assert laws.truth("D1-M") == pytest.approx(1.60025, abs=1e-12)
    assert laws.truth("D1-C") == pytest.approx(1.53875, abs=1e-12)
    for law in ("D1", "D1-C"):
        frame = laws.draw_law(law, 400_000, 7)
        a = frame["A"].to_numpy() + laws.DELTA
        w1 = frame["W1"].to_numpy()
        mean = (
            a * (1 + 0.4 * w1)
            - 0.15 * a**2
            + 0.5 * w1**2
            + 0.8 * frame["W2"].to_numpy() * frame["W3"].to_numpy()
            + frame["B1"].to_numpy()
            + (0.5 * frame["W5"].to_numpy() if law == "D1-C" else 0.0)
        )
        assert float(mean.mean()) == pytest.approx(laws.truth(law), abs=0.02)


def test_the_oracle_is_the_laws_conditional_cdf_and_ratio() -> None:
    for law in ("D1", "D1-C"):
        frame = laws.draw_law(law, 200_000, 8)
        u = laws.oracle_pit(law, frame)
        assert stats.kstest(u, "uniform").pvalue > 1e-4
        ratio = laws.oracle_ratio(law, frame)
        assert float(ratio.mean()) == pytest.approx(1.0, abs=0.01)
        # Witness: the D1 variance on D1-C is not the conditional law.
        if law == "D1-C":
            wrong = stats.norm.cdf(frame["A"].to_numpy() - laws.dose_mean(frame))
            assert stats.kstest(wrong, "uniform").pvalue < 1e-6


def test_the_missing_outcome_law_observes_about_80_percent() -> None:
    frame = laws.draw_law("D1-M", 100_000, 9)
    assert 0.77 < frame["d"].mean() < 0.83
    assert frame["Y"].isna().sum() == (frame["d"] == 0).sum()


def test_the_classifier_ratio_design_holds_the_interaction() -> None:
    x = np.arange(12.0).reshape(2, 6)
    full = laws.Product(3, 5).transform(x)
    np.testing.assert_array_equal(full[:, -1], x[:, 3] * x[:, 5])
    reduced = laws.ratio_classifier(reduced=True).steps[0][1]
    assert (reduced.left, reduced.right) == (2, 4)


# ---- the rules ----------------------------------------------------------------------------------


def test_the_level_range_is_the_binomial_99_range() -> None:
    low, high = stats.binom.ppf([0.005, 0.995], 1_000, 0.05)
    assert (int(low), int(high)) == rules.LEVEL_RANGE
    assert rules.two_sided_level(50) and not rules.two_sided_level(32)
    assert not rules.two_sided_level(70)
    assert rules.one_sided_level(10) and not rules.one_sided_level(70)
    assert rules.exceeds_level(70) and not rules.exceeds_level(69)


def test_the_detection_floor_is_a_lower_bound_of_080() -> None:
    assert rules.rejection_interval(172, 200).lower >= 0.80
    assert rules.rejection_interval(171, 200).lower < 0.80
    assert rules.detects(10, 200, 190, 200)
    assert not rules.detects(10, 200, 171, 200)  # below the floor
    assert not rules.detects(175, 200, 190, 200)  # intervals overlap
    assert rules.separates(2, 200, 60, 200) and not rules.separates(20, 200, 30, 200)


def test_the_scaled_check_reads_the_arithmetic() -> None:
    rho = np.array([0.9, 1.1, 1.3])
    assert rules.scaled_matches(rho, rho / 0.8, 0.8)
    assert not rules.scaled_matches(rho, rho / 0.8 * 1.001, 0.8)


# ---- the family's pass probabilities ------------------------------------------------------------


@pytest.fixture(scope="module")
def family() -> dict[str, float]:
    return rules.family_probabilities()


def test_the_separation_rules_stay_gated_on_the_confirmation_alone() -> None:
    """The M3 confirmation on the declared pipelines: G5 11/20 against 0/40, G6 11/20 against
    1/40, G9 16/20 against 1/20, each gated by itself (rev B4)."""
    for rule, (failing, valid) in rules.CONFIRMATION.items():
        probability = rules.jeffreys_pass_probability(failing, valid)
        assert probability >= rules.PASSPROB_GATE, (rule, probability)
        assert probability >= 0.999, (rule, probability)
    # Witness: a confirmation whose valid side rejected as often as its failing side fails.
    assert rules.jeffreys_pass_probability((11, 20), (22, 40)) < rules.PASSPROB_GATE


def test_the_separation_rules_stay_gated_on_the_declared_pilots(family: dict[str, float]) -> None:
    """Plan-B 5.3: G5 (33/60 against 2/50), G6 (38/80 against 1/40), G9 (14/20 against 1/20)."""
    for rule in ("G5", "G6", "G9"):
        assert family[rule] >= rules.PASSPROB_GATE
        assert family[rule] >= 0.999, (rule, family[rule])
    assert rules.separation_probability(*rules.CORNERS["G5"], 200) > 0.999
    assert rules.separation_probability(*rules.CORNERS["G6"], 200) == pytest.approx(
        0.995, abs=0.003
    )
    # Witness: at a Q-ok count of 14 of 50 the G5 rule crosses the gate (the "about 0.25").
    crossing = rules.jeffreys_pass_probability((33, 60), (14, 50), draws=4_000)
    assert crossing < 0.95


def test_the_level_and_control_probabilities(family: dict[str, float]) -> None:
    assert family["G1"] == pytest.approx(0.993, abs=0.001)
    assert family["G7"] == family["G1"]
    assert family["G3"] > 0.9995
    assert family["G8"] == pytest.approx(0.9998, abs=0.0002)
    assert family["C6"] == pytest.approx(0.993, abs=0.001)
    assert rules.level_probability(0.052, two_sided=False) == pytest.approx(0.99, abs=0.006)
    assert rules.detection_probability(0.95, 0.25) > 0.999
    assert rules.detection_probability(0.90, 0.25) == pytest.approx(0.973, abs=0.002)


def test_the_family_product_is_about_0979(family: dict[str, float]) -> None:
    product = rules.family_product(family)
    assert product == pytest.approx(0.979, abs=0.003)
    pessimistic = (
        product
        * rules.detection_probability(0.90, 0.25)
        * rules.separation_probability(*rules.CORNERS["G6"], 200)
        / family["G6"]
        * rules.level_probability(0.052, two_sided=False)
        / family["G8"]
    )
    assert pessimistic == pytest.approx(0.94, abs=0.01)


# ---- the tail-index warning and the balance levels ----------------------------------------------


def _tail_rates(scale: float | None, n: int, sets: int) -> tuple[float, float, float]:
    """The warning rate, the flag rate, and the warning's rate among the flagged data sets."""
    warned = flagged = both = 0
    for index in range(sets):
        seed = stream_seed(study.STUDY, "tail_design", str(scale), n, index)
        reading = cells.tail_sample(scale, n, seed)
        warned += reading["warned"]
        flagged += reading["flagged"]
        both += reading["warned"] and reading["flagged"]
    return warned / sets, flagged / sets, (both / flagged if flagged else math.nan)


def _within(rate: float, measured: float, sets: int, sds: float = 4.0) -> bool:
    return abs(rate - measured) <= sds * math.sqrt(max(measured * (1 - measured), 1e-4) / sets)


@pytest.fixture(scope="module")
def tails() -> dict[tuple[float | None, int], tuple[float, float, float]]:
    settings: list[tuple[float | None, int, int]] = [
        (1.5, 1_000, 2_000),
        (1.5, 250, 2_000),
        (1.3, 1_000, 2_000),
        (None, 1_000, 1_000),
        (None, 250, 1_000),
    ]
    return {(scale, n): _tail_rates(scale, n, sets) for scale, n, sets in settings}


def test_the_warning_rates_recompute(tails: Any) -> None:
    """Plan-B 2.3: the warning fires in 0.88 and 0.76 of Scale(1.5) fits, 0.34 of Scale(1.3)
    fits, and almost never on D1's shift ratio."""
    assert _within(tails[(1.5, 1_000)][0], 0.88, 2_000)
    assert _within(tails[(1.5, 250)][0], 0.76, 2_000)
    assert _within(tails[(1.3, 1_000)][0], 0.34, 2_000)
    assert tails[(None, 1_000)][0] <= 0.002
    assert tails[(None, 250)][0] <= 0.003


def test_the_balance_levels_the_docs_quote(tails: Any) -> None:
    """Scale(1.5)'s level is about 0.09 at n = 1000 (the cost of an infinite second moment);
    D1's is at or below 0.05."""
    assert 0.06 <= tails[(1.5, 1_000)][1] <= 0.13
    assert tails[(None, 1_000)][1] <= 0.065


def test_a_flag_and_the_warning_go_together_less_often_than_the_warning_fires(
    tails: Any,
) -> None:
    """Plan-B 2.3 (review B3 m1): among the true-ratio data sets the test flagged, the warning
    fired less often than it fires overall, so a flag is not attributed to the tail."""
    for key in ((1.5, 1_000), (1.5, 250), (1.3, 1_000)):
        warned, _, among_flagged = tails[key]
        assert among_flagged < warned, (key, among_flagged, warned)


# ---- the summary on synthetic rows --------------------------------------------------------------


def _synthetic_rows(**rates: float) -> pd.DataFrame:
    """One row per declared cell and data set, flagged at the given or default rates."""
    default = {
        "Q-ok__coverage": 0.2,
        "Q-drop__coverage": 0.97,
        "Q-drop__intercept": 0.05,
        "Q-drop__restricted": 0.1,
        "Q-ratio-ok__balance": 0.02,
        "Q-ratio-mis__balance": 1.0,
        "Q-ratio-mis__narrow": 0.04,
        "D1__coverage": 0.05,
        "D1__balance": 0.04,
        "D1__balance_right_at_a": 1.0,
        "D1-C__coverage": 0.05,
        "D1-C__coverage_all_rows": 0.13,
        "D1-C__balance": 0.045,
        "D1-C__balance_rows": 0.12,
        "Q-ok__top": 0.03,
        "Q-ins__top": 0.55,
        "Q-ok-C__top": 0.03,
        "Q-ins-C__top": 0.5,
        "Q-ok-M__top": 0.05,
        "Q-ins-M__top": 0.7,
    }
    default.update(rates)
    rng = np.random.default_rng(5)
    counts = {
        study.COVERAGE_FAMILY: study.COVERAGE_SETS,
        study.BALANCE_FAMILY: study.BALANCE_SETS,
        study.LADDER_FAMILY: study.LADDER_SETS,
        study.DRIFT_FAMILY: study.DRIFT_SETS,
    }
    rows = []
    for family, cells_of_family in study.PROPERTY_CELLS.items():
        for cell in cells_of_family:
            owner = cell.split("__")[0]
            if family == study.ORACLE_FAMILY:
                total = 1_000
            elif family == study.STATUS_FAMILY:
                total = 20
            else:
                total = counts[family][owner]
            rate = default.get(cell, 0.05)
            flags = np.zeros(total, dtype=bool)
            flags[: round(rate * total)] = True
            for index in range(total):
                rho = 1.2 if flags[index] else 1.0
                rows.append(
                    properties._row(
                        family,
                        cell,
                        index,
                        total,
                        truth=1.0,
                        estimate=rho if family == study.LADDER_FAMILY else float(rng.random()),
                        std_error=1.0,
                        rejected=bool(flags[index]),
                    )
                )
    frame = pd.DataFrame(rows)
    top = frame["cell"] == "Q-ok__top"
    scaled = frame["cell"] == "Q-ok__scaled_top"
    frame.loc[scaled, "estimate"] = frame.loc[top, "estimate"].to_numpy() / cells.SE_SCALE
    return frame


def test_every_rule_holds_on_rows_at_the_plans_rates() -> None:
    verdicts = properties.rule_verdicts(_synthetic_rows())
    assert all(verdicts.values()), {k: v for k, v in verdicts.items() if not v}


@pytest.mark.parametrize(
    ("rule", "cell", "rate"),
    [
        ("G1", "D1__coverage", 0.08),
        ("G3", "D1__balance", 0.08),
        ("G7", "D1-C__coverage", 0.02),
        ("G8", "D1-C__balance", 0.08),
        ("C3", "D1__balance_right_at_a", 0.05),
        ("C5", "D1-C__coverage_all_rows", 0.05),
        ("C6", "D1-C__balance_rows", 0.06),
        ("G2", "Q-drop__coverage", 0.8),
        ("C1", "Q-drop__intercept", 0.95),
        ("C2", "Q-drop__restricted", 0.95),
        ("G4", "Q-ratio-mis__balance", 0.5),
        ("C4", "Q-ratio-mis__narrow", 0.95),
        ("G5", "Q-ins__top", 0.05),
        ("G6", "Q-ins-C__top", 0.05),
        ("G9", "Q-ins-M__top", 0.05),
    ],
)
def test_each_rule_fails_on_its_defect(rule: str, cell: str, rate: float) -> None:
    verdicts = properties.rule_verdicts(_synthetic_rows(**{cell: rate}))
    assert not verdicts[rule]
    assert all(value for key, value in verdicts.items() if key != rule)


def test_the_scaled_rule_fails_when_the_arithmetic_moves() -> None:
    rows = _synthetic_rows()
    scaled = rows["cell"] == "Q-ok__scaled_top"
    rows.loc[scaled, "estimate"] *= 1.01
    assert not properties.rule_verdicts(rows)["G5'"]


def test_the_ladder_rules_count_upward_rejections_only() -> None:
    rows = _synthetic_rows()
    rows.loc[rows["cell"] == "Q-ins__top", "estimate"] = 0.8
    assert not properties.rule_verdicts(rows)["G5"]


def test_the_summary_writes_each_verdict_on_its_cell() -> None:
    summary = properties.summarize_properties(_synthetic_rows()).set_index(["property", "cell"])
    assert summary["passed"].all()
    failing = properties.summarize_properties(_synthetic_rows(**{"Q-drop__coverage": 0.5}))
    failing = failing.set_index(["property", "cell"])
    assert not failing.loc[(study.COVERAGE_FAMILY, "Q-drop__coverage"), "passed"]
    assert failing["passed"].sum() == len(failing) - 1


# ---- a tiny smoke of the fit-free keys ----------------------------------------------------------


@pytest.mark.parametrize("which", ["D1/coverage", "D1/balance", "D1-C/coverage", "D1-C/balance"])
def test_an_oracle_key_writes_its_cells(which: str) -> None:
    key = (study.ORACLE_FAMILY, which, 0, 2, study.SMOKE)
    rows = properties._fit_key(key, properties._draw(key))
    assert sorted(f"{row['property']}/{row['cell']}" for row in rows) == sorted(
        properties._cells_of(key)
    )


# ---- the property differential's witnesses ----------------------------------------------------

#: The controls whose input no perturbation of the differential moves: each reads a rejection
#: count that every kind leaves inside its rule's range.
UNPERTURBED_CONTROLS = {
    "C1": (study.COVERAGE_FAMILY, "Q-drop__intercept"),
    "C2": (study.COVERAGE_FAMILY, "Q-drop__restricted"),
    "C4": (study.BALANCE_FAMILY, "Q-ratio-mis__narrow"),
}


def control_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind C1, C2 and C4: the differential's rows of the study (its committed
    rows), then each control's cell flagged on every data set.

    ``clause-binding-reasons.csv`` names this function in each control's ``unperturbed input``
    reason. On the committed rows each control fails the detection rule, so it holds; with every
    data set flagged its count detects, and the control alone fails its cell.
    """
    from tests.canonical import property_differential as differential

    base = differential.subject_rows(study.STUDY.slug)
    frames = [base.copy()]
    for family, cell in UNPERTURBED_CONTROLS.values():
        flagged = base.copy()
        where = (flagged["property"] == family) & (flagged["cell"] == cell)
        flagged.loc[where, "rejected"] = 1
        flagged.loc[where, "covered"] = 0
        frames.append(flagged)
    return frames


@pytest.mark.parametrize("rule", sorted(UNPERTURBED_CONTROLS))
def test_each_unperturbed_control_is_bound_by_its_witness_rows(rule: str) -> None:
    """Each control passes on the synthetic rows and alone decides a failure on its flagged
    frame, and the rule agrees with the study on every frame."""
    from tests.studies.evidence import property_failures as pf

    family, cell = UNPERTURBED_CONTROLS[rule]
    clause = f"{rule} on {cell}"
    frames = control_witness_rows()
    with pf.reduced(study.STUDY) as cheap:
        assert pf.decides_both_ways(properties, cheap, frames, family, clause) == []
        # Mutation control: the passing frame alone binds nothing.
        alone = pf.decides_both_ways(properties, cheap, frames[:1], family, clause)
    assert any("not both" in problem for problem in alone), alone


# ---- the committed truths ---------------------------------------------------------------------


def _committed_truth(family: str, cell: str) -> float:
    """The truth a committed row must carry: the law's ``psi`` where it is an estimate, else
    the value the tool's reading sits at under its null (``rho = 1``, a zero moment or move)."""
    pipeline, name = cell.split("__", 1)
    if family == study.STATUS_FAMILY or (family == study.DRIFT_FAMILY and name == "base"):
        return laws.truth(laws.PIPELINES[pipeline].law)
    if family == study.LADDER_FAMILY and name != "drift":
        return 1.0
    return 0.0


def test_every_committed_property_truth_is_its_law_s_own() -> None:
    # The generic truth-binding test of ``test_method_evidence`` reads a law's ``truth()``
    # integral, and most of this study's rows read a tool against its null rather than an
    # estimand, so the binding is stated here, on every committed row.
    from tests.studies.evidence.manifest import read_rows

    rows = read_rows(study.STUDY.artifact("property-replicates.parquet"))
    for (family, cell), group in rows.groupby(["property", "cell"]):
        expected = _committed_truth(str(family), str(cell))
        assert np.allclose(group["truth"].to_numpy(dtype=float), expected, rtol=1e-12), (
            family,
            cell,
        )


def test_a_displaced_truth_is_found() -> None:
    # Deliberate mutation: D1's psi on a D1-C status row, or D1-C's on a D1 row, must differ.
    assert not np.isclose(
        _committed_truth(study.STATUS_FAMILY, "Q-ok-C__n1000"),
        _committed_truth(study.STATUS_FAMILY, "Q-ok__n1000"),
    )
    assert _committed_truth(study.LADDER_FAMILY, "Q-ok__top") != _committed_truth(
        study.LADDER_FAMILY, "Q-ok-M__drift"
    )


# ---- the declared supplement (review B3, finding B1) -----------------------------------------


def test_the_supplement_replays_every_committed_coverage_and_balance_key() -> None:
    from tests.studies import learner_assessment_dose_supplement as supplement

    keys = supplement.supplement_keys()
    replayed = [key for key in keys if key[0] == "replay"]
    assert len(replayed) == 1_000
    declared = {
        key
        for key in properties.payloads()
        if key[0] in (study.COVERAGE_FAMILY, study.BALANCE_FAMILY)
    }
    assert {supplement.study_key(key) for key in replayed} == declared
    for key in replayed:
        sample, tool = supplement.seeds_of(key)
        assert sample == study.sample_seed(key[1], key[2], key[3])
        assert tool == study.tool_seed(key[1], key[2], key[3])


def test_the_supplement_s_large_cell_is_declared() -> None:
    from tests.studies import learner_assessment_dose_supplement as supplement

    large = [key for key in supplement.supplement_keys() if key[0] == "large"]
    assert (supplement.LARGE_PIPELINE, supplement.LARGE_N, supplement.LARGE_SETS) == (
        "Q-ok",
        4_000,
        200,
    )
    assert large == [("large", supplement.STREAM, "Q-ok", index) for index in range(200)]
    assert supplement.REPLAY_TOLERANCE == 1e-9
    smoke = supplement.supplement_keys(smoke=True)
    assert {key[1] for key in smoke if key[0] == "large"} == {supplement.SMOKE_STREAM}


def test_the_supplement_s_seeds_are_disjoint_from_every_other_key() -> None:
    from tests.studies import learner_assessment_dose_supplement as supplement

    def seeds(stream: str) -> tuple[set[int], set[int]]:
        samples, tools = set(), set()
        for key in properties.payloads(1.0 if stream == study.DECLARED else 0.01, stream):
            family, pipeline, index = key[0], key[1], key[2]
            if family == study.STATUS_FAMILY:
                name, size = pipeline.split("/")
                samples.add(study.sample_seed(family, name, index, int(size), stream))
            else:
                samples.add(study.sample_seed(family, pipeline, index, stream=stream))
            tools.add(study.tool_seed(family, pipeline, index, stream))
        return samples, tools

    samples, tools = seeds(study.DECLARED)
    smoke_samples, smoke_tools = seeds(study.SMOKE)
    others = samples | tools | smoke_samples | smoke_tools
    large = [supplement.large_seeds(i) for i in range(supplement.LARGE_SETS)]
    smoke = [supplement.large_seeds(i, supplement.SMOKE_STREAM) for i in range(200)]
    drawn = {seed for pair in large for seed in pair}
    assert len(drawn) == 2 * supplement.LARGE_SETS
    assert not drawn & others
    assert not drawn & {seed for pair in smoke for seed in pair}


def _committed_supplement_rows() -> pd.DataFrame:
    from tests.studies import learner_assessment_dose_supplement as supplement

    return supplement.committed_rows()


def test_the_replay_holds_the_committed_rows_and_finds_a_moved_flag() -> None:
    from tests.studies import learner_assessment_dose_supplement as supplement

    committed = _committed_supplement_rows()
    key = ("replay", study.COVERAGE_FAMILY, "Q-drop", 7)
    mine = committed.loc[
        (committed["property"] == key[1])
        & (committed["replicate"] == key[3])
        & committed["cell"].str.startswith("Q-drop__")
    ]
    rows = mine.to_dict("records")
    assert len(rows) == 4
    assert supplement.replay_misses(key, rows, committed) == []
    # Deliberate mutations: a flipped flag, an estimate moved past the tolerance, a lost cell.
    flipped = [dict(row) for row in rows]
    flipped[0]["rejected"] = 1 - int(flipped[0]["rejected"])
    assert any("rejected" in m for m in supplement.replay_misses(key, flipped, committed))
    moved = [dict(row) for row in rows]
    moved[1]["estimate"] = float(moved[1]["estimate"]) + 1e-6
    assert any("estimate" in m for m in supplement.replay_misses(key, moved, committed))
    within = [dict(row) for row in rows]
    within[1]["estimate"] = float(within[1]["estimate"]) * (1 + 1e-12)
    assert supplement.replay_misses(key, within, committed) == []
    assert supplement.replay_misses(key, rows[1:], committed)


def test_a_replay_miss_publishes_nothing() -> None:
    from tests.canonical.learner_assessment_dose import supplement as driver

    committed = _committed_supplement_rows()
    row = committed.loc[
        (committed["property"] == study.BALANCE_FAMILY)
        & (committed["cell"] == "Q-ratio-int__balance")
        & (committed["replicate"] == 3)
    ].to_dict("records")[0]
    good = {
        "key": ["replay", study.BALANCE_FAMILY, "Q-ratio-int", 3],
        "rows": [row],
        "readings": [],
        "seconds": 1.0,
    }
    bad = {**good, "rows": [{**row, "rejected": 1 - int(row["rejected"])}]}
    assert driver.evaluate([good])[3] == []
    assert driver.evaluate([bad])[3]
    lost = {"key": ["replay", study.BALANCE_FAMILY, "Q-ratio-int", 3], "error": "boom"}
    assert driver.evaluate([lost])[4] == [lost]


def test_the_tail_warning_reading_is_the_library_s_rule() -> None:
    from types import SimpleNamespace

    from cleverly.validation import _density_checks as dc
    from cleverly.validation._learner_assessment import BALANCE_TAIL_WARNING
    from tests.studies import learner_assessment_dose_supplement as supplement

    assert dc.BALANCE_TAIL_INDEX == 2.5
    printed = BALANCE_TAIL_WARNING.format(index="2.10")
    for index, text, warned in ((2.1, printed, 1.0), (2.6, "", 0.0)):
        check = SimpleNamespace(
            flagged=False, values={"tail_index[+0.5]": index, "max_abs_z": 1.0}, reading=text
        )
        out = supplement.readings_of(
            {"ratio_balance": check}, family="f", pipeline="p", replicate=0, n=1
        )
        by_label = {row["label"]: row["value"] for row in out}
        assert by_label["tail_warning[+0.5]"] == warned
        assert by_label["warning_printed"] == warned


# ---- the supplement's record (review B4, S2; lands with the artifacts) ------------------------

SUPPLEMENT_FILES = ("readings.parquet", "rows.parquet", "summary.csv", "replay.csv")


def _sha256(path: Any) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def supplement_findings(directory: Any, artifacts: Any = None) -> list[str]:
    """Each way a supplement record departs from the committed declared run.

    The manifest's hashes must match its files and its baseline the committed rows; the replay
    must hold every committed row of the coverage and balance families with no miss; and each
    replayed key's recorded flags must be the committed row's ``rejected`` (review B4, N1).
    """
    import json

    from tests.studies import learner_assessment_dose_supplement as supplement
    from tests.studies.evidence.manifest import read_rows

    artifacts = study.STUDY.artifacts if artifacts is None else artifacts
    manifest = json.loads((directory / "manifest.json").read_text())
    findings = []
    for name in SUPPLEMENT_FILES:
        if manifest["sha256"].get(name) != _sha256(directory / name):
            findings.append(f"{name}: hash differs from the manifest")
    for name in ("property-replicates.parquet", "manifest.json"):
        if manifest["baseline"].get(name) != _sha256(artifacts / name):
            findings.append(f"baseline {name}: not the committed file")
    committed = read_rows(artifacts / "property-replicates.parquet")
    families = {family for family, _ in supplement.REPLAYED}
    committed = committed.loc[committed["property"].isin(families)]
    if manifest["replay_misses"] != 0:
        findings.append(f"replay_misses is {manifest['replay_misses']}")
    if manifest["replayed_rows"] != len(committed):
        findings.append(f"replayed_rows {manifest['replayed_rows']} != {len(committed)} committed")
    replay = pd.read_csv(directory / "replay.csv")
    if len(replay) != sum(supplement.REPLAYED.values()) or replay["misses"].any():
        findings.append("replay.csv does not hold every replayed key with no miss")
    readings = read_rows(directory / "readings.parquet")
    flags = readings.loc[(readings["label"] == "flagged") & (readings["n"] == study.N)]
    cell_of = {"density": "coverage", "ratio_balance": "balance"}
    rejected = {
        (str(r.property), str(r.cell), int(r.replicate)): int(r.rejected)
        for r in committed.itertuples()
    }
    for r in flags.itertuples():
        cell = f"{r.pipeline}__{cell_of[str(r.check)]}"
        if rejected.get((str(r.family), cell, int(r.replicate))) != int(r.value):
            findings.append(f"{r.family}/{cell} {r.replicate}: recorded flag is not the row's")
    return findings


@pytest.mark.skipif(
    not (study.STUDY.artifacts / "supplement" / "manifest.json").exists(),
    reason="the declared supplement has not run yet; its registration removes this skip",
)
def test_the_supplement_record_replays_the_committed_run() -> None:
    assert supplement_findings(study.STUDY.artifacts / "supplement") == []


def test_a_departing_supplement_record_is_found(tmp_path: Any) -> None:
    # A synthetic record built from the committed rows, then broken on purpose.
    import json
    import shutil

    from tests.studies import learner_assessment_dose_supplement as supplement
    from tests.studies.evidence.manifest import write_rows

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("property-replicates.parquet", "manifest.json"):
        shutil.copyfile(study.STUDY.artifacts / name, artifacts / name)
    committed = supplement.committed_rows()
    tool = committed.loc[committed["cell"].str.endswith(("__coverage", "__balance"))]
    readings = pd.DataFrame(
        {
            "family": tool["property"],
            "pipeline": tool["cell"].str.split("__").str[0],
            "replicate": tool["replicate"],
            "n": study.N,
            "check": tool["cell"]
            .str.endswith("__coverage")
            .map({True: "density", False: "ratio_balance"}),
            "label": "flagged",
            "value": tool["rejected"].astype(float),
        }
    )
    record = tmp_path / "supplement"
    record.mkdir()

    def write(readings: pd.DataFrame, misses: int = 0, rows: int = len(committed)) -> None:
        write_rows(readings, record / "readings.parquet")
        write_rows(pd.DataFrame({"cell": ["x"]}), record / "rows.parquet")
        (record / "summary.csv").write_text("pipeline\n")
        replay = pd.DataFrame(
            [
                {"family": f, "pipeline": p, "replicate": i, "misses": 0}
                for (f, p), total in supplement.REPLAYED.items()
                for i in range(total)
            ]
        )
        replay.to_csv(record / "replay.csv", index=False)
        manifest = {
            "baseline": {
                n: _sha256(artifacts / n) for n in ("property-replicates.parquet", "manifest.json")
            },
            "replay_misses": misses,
            "replayed_rows": rows,
            "sha256": {n: _sha256(record / n) for n in SUPPLEMENT_FILES},
        }
        (record / "manifest.json").write_text(json.dumps(manifest))

    write(readings)
    assert supplement_findings(record, artifacts) == []
    flipped = readings.copy()
    flipped.iloc[0, flipped.columns.get_loc("value")] = 1.0 - flipped.iloc[0]["value"]
    write(flipped)
    assert any("recorded flag" in f for f in supplement_findings(record, artifacts))
    write(readings, misses=1)
    assert any("replay_misses" in f for f in supplement_findings(record, artifacts))
    write(readings, rows=len(committed) - 1)
    assert any("replayed_rows" in f for f in supplement_findings(record, artifacts))
    write(readings)
    (record / "summary.csv").write_text("pipeline\nedited\n")
    assert any("summary.csv" in f for f in supplement_findings(record, artifacts))
    write(readings)
    (artifacts / "manifest.json").write_text("{}")
    assert any("baseline manifest.json" in f for f in supplement_findings(record, artifacts))
