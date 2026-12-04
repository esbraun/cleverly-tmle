"""The declared design of the X130 Part D study (``learner-assessment-families``), before any run.

The design is declared before the screen and the pilot read results (X130 plan-D rev D3, section
5). This module pins its counts, seeds, truths and budget, checks each rule of
:mod:`tests.studies._learner_assessment_families_rules` on synthetic numbers with a witness that
it can fail, recomputes the family table and M2's labelling rule, checks the P-se-CS screen and
G9's entry, asserts that each "Printed:" item of plan 5.3 has a printed column the declared run
writes, and checks the driver: the stages' waits, the shards, a resume from checkpoints and the
merge's refusals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tests.studies import _learner_assessment_families_cells as cells
from tests.studies import _learner_assessment_families_laws as laws
from tests.studies import _learner_assessment_families_rules as rules
from tests.studies import learner_assessment_families as study
from tests.studies import learner_assessment_families_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS

pytestmark = pytest.mark.xdist_group("learner_assessment_families_design")

#: A screen record for the tests that need the screened candidate's cells.
SCREEN = study.ScreenRecord(
    ratios={"P-se-CS-i": 0.95, "P-se-CS-ii": 0.82, "P-se-CS-iii": 0.86}, chosen="P-se-CS-ii"
)
RECORD = study.PilotRecord(
    c1=20,
    c2=20,
    c3=20,
    g4=0.995,
    g9=0.995,
    k5_replaced=False,
    separations={},
    labels={},
)


@pytest.fixture
def screened(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "SCREEN_RECORD", SCREEN)


# ---- counts, budget and seeds -------------------------------------------------------------------


def test_the_counts_are_the_plans() -> None:
    declared = study.DECLARED_COUNTS
    for group in study.HISTORY.values():
        for pipeline in group:
            assert declared[("history", pipeline)] == 200
    assert declared[("history_small", "P-hdrop")] == 200 and study.SMALL_N == 1_000
    for oracle in ("oracle-M", "oracle-CS", "oracle-L1"):
        assert declared[("oracle", oracle)] == 1_000
    for pipeline in ("P-ok-M", "P-ins-M", "P-bSL", "P-ok-CS"):
        assert declared[("ladder", pipeline)] == 200
    for pipeline in ("P-ok-M", "P-bslow", "P-ok-CS"):
        assert declared[("drift", pipeline)] == 50
    assert study.PRIMARY_REPLICATES == 1_000 and study.STUDY.replicates == 1_000
    assert study.STUDY.n == laws.MEDIATION_N == 2_000
    assert laws.SIZES == {"S": 2_000, "CS": 1_000, "L1": 1_000}
    assert cells.LADDER == (0.7,) and cells.LADDER_REFITS == 120 and cells.SE_SCALE == 0.8
    # Plan 5.5's direct simulations at R = 1000; P-ok-M's is the primary phase (n3).
    assert "P-ok-M" not in study.DIRECT_PIPELINES
    assert set(study.declared_direct(None).values()) == {1_000}


def test_the_screened_candidate_joins_the_ladder_and_the_direct_simulations() -> None:
    counts = study.declared_counts(SCREEN)
    assert counts[("ladder", "P-se-CS-ii")] == 200
    assert study.declared_direct(SCREEN)[("P-se-CS-ii", 1_000)] == 1_000
    empty = study.ScreenRecord(ratios={}, chosen=None)
    assert not any(p.startswith("P-se-CS") for _, p in study.declared_counts(empty))


def test_the_pilot_and_screen_counts_are_the_plans(screened: None) -> None:
    pilot = study.counts_of(study.PILOT)
    oracle = {k: v for k, v in pilot.items() if k[0] == "oracle"}
    assert set(oracle.values()) == {400}
    rest = {k: v for k, v in pilot.items() if k[0] in ("history", "ladder")}
    assert set(rest.values()) == {40}
    assert pilot[("ladder", "P-se-CS-ii")] == 40
    direct = {k[1]: v for k, v in pilot.items() if k[0] == "direct"}
    assert set(direct.values()) == {200}
    entry = {"P-ok-M@2000", "P-bSL@2000", "P-ok-CS@1000"}
    labelled = {f"{a}@{laws.SIZES[laws.law_of(a)]}" for a in laws.M2_COMPARISONS}
    assert entry | labelled <= set(direct)
    assert not any(k[0] in ("drift", "history_small") for k in pilot)
    screen = study.counts_of(study.SCREEN)
    assert screen == {("direct", f"{name}@1000"): 200 for name in laws.SE_CANDIDATES}


def test_the_budget_is_the_plans(screened: None) -> None:
    """Plan 5.5: about 105 CPU-h, plus or minus half; the pilot and the screen about 20.5."""
    declared = study.budget(study.DECLARED)
    assert 105 * 0.5 <= declared["total"] <= 105 * 1.5
    assert declared["total"] == pytest.approx(105, abs=5)
    pilot = study.budget(study.PILOT)["total"] + study.budget(study.SCREEN)["total"]
    assert pilot == pytest.approx(20.5, abs=1.5)
    hours = [
        sum(study.key_seconds(key[0], key[1]) for key in properties.shard_payloads((k, 5))) / 3600
        for k in range(1, 6)
    ]
    assert max(hours) - min(hours) < 1.0
    measured = study.budget(study.PILOT, measured={("ladder", "P-ok-CS"): 0.0})
    assert measured["total"] < study.budget(study.PILOT)["total"]


def test_the_shards_cover_every_key_once(screened: None) -> None:
    keys = properties.payloads(study.DECLARED)
    parts = [properties.shard_payloads((k, 5)) for k in range(1, 6)]
    merged = [key for part in parts for key in part]
    assert sorted(merged) == sorted(keys) and len(set(merged)) == len(merged)
    files = properties.shard_checkpoints(None)
    assert len(set(files)) == len(files) == len(keys)
    smoke = properties.payloads(study.DECLARED, budget=2)
    assert {key[4] for key in smoke} == {study.SMOKE} and max(key[3] for key in smoke) == 2
    with pytest.raises(ValueError, match="is not one of"):
        properties.shard_payloads((6, 5))


def test_every_key_writes_its_declared_cells() -> None:
    keys = properties.payloads(study.DECLARED)
    written: dict[str, set[str]] = {}
    for key in keys:
        for name in properties._cells_of(key):
            family, cell = name.split("/", 1)
            written.setdefault(family, set()).add(cell)
    assert written == {family: set(found) for family, found in study.PROPERTY_CELLS.items()}
    assert set(study.PROPERTY_CELLS) == set(study.FAMILIES.values())


def _stage_seeds(stage: str) -> set[int]:
    return {
        study.data_seed(stage, kind, pipeline, index)
        for (kind, pipeline), count in study.counts_of(stage).items()
        for index in range(count)
        if kind != "direct"
    } | {
        study.draw_seed(stage, pipeline, index)
        for (kind, pipeline), count in study.counts_of(stage).items()
        for index in range(count)
        if kind == "direct"
    }


def test_seeds_are_off_the_probes_and_distinct_across_stages(screened: None) -> None:
    by_stage = {stage: _stage_seeds(stage) for stage in study.STAGES}
    smoke = {
        study.data_seed(study.SMOKE, kind, pipeline, index)
        for kind, pipeline in study.counts_of(study.DECLARED)
        for index in range(2)
    }
    every = [*by_stage.values(), smoke]
    for i, one in enumerate(every):
        assert min(one) >= study.PROBE_SEED_FLOOR
        low, high = study.PROBE_SEED_RANGE
        assert not any(low <= seed < high for seed in one)
        for other in every[i + 1 :]:
            assert not one & other
    with pytest.raises(ValueError, match="unknown stream"):
        study.seed_of("other", 1)
    # A pipeline's data sets are shared across its cells (C-M1, C-M2, C-M3 read P-ok-M's), but
    # the tool seeds, the oracles, the n = 1000 line and the direct simulations are their own.
    assert study.data_seed(study.DECLARED, "history", "P-ok-M", 3) == study.data_seed(
        study.DECLARED, "ladder", "P-ok-M", 3
    )
    assert study.tool_seed(study.DECLARED, "history", "P-ok-M", 3) != study.tool_seed(
        study.DECLARED, "ladder", "P-ok-M", 3
    )
    assert study.data_seed(study.DECLARED, "history_small", "P-hdrop", 0) != study.data_seed(
        study.DECLARED, "history", "P-hdrop", 0
    )
    assert study.draw_seed(study.DECLARED, "P-hSL@2000", 7) == study.seed_of(
        "direct", "draw", "P-hSL@2000", 7
    )


def test_no_seed_is_a_source_studys_or_another_part_d_root() -> None:
    """The streams reuse no seed of the source studies (plan 5.3, "Seeds")."""
    from tests.studies import learner_assessment_dose, learner_assessment_point
    from tests.studies import learner_assessment_longitudinal as part_c
    from tests.studies.evidence.registry import registered
    from tests.studies.evidence.seeds import replicate_seed

    # Every other registered study: this one is registered with its committed run.
    studies = [record for record in registered() if record.slug != study.STUDY.slug]
    roots: set[int | None] = {
        learner_assessment_point.SEED,
        learner_assessment_dose.SEED,
        part_c.SEED,
    }
    roots |= {record.seed for record in studies} | {record.resampling_seed for record in studies}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    sources = [r for r in studies if r.slug in ("mediation-static", "continuous-survival")]
    sources.append(learner_assessment_point.STUDY)
    taken = {
        replicate_seed(record, scenario, index)
        for record in sources
        for scenario in record.scenarios
        for index in range(record.replicates)
    }
    assert taken
    assert not _stage_seeds(study.DECLARED) & taken
    assert not _stage_seeds(study.PILOT) & taken


# ---- truths and laws ----------------------------------------------------------------------------


def test_the_truths_are_the_registered_ones() -> None:
    from tests.studies import continuous_survival_law as cs_law
    from tests.studies import mediation_static

    assert laws.truth("P-ok-M") == pytest.approx(mediation_static.truths("S")["ide"], abs=1e-12)
    assert laws.truth("P-hdrop") == pytest.approx(0.155112, abs=1e-6)
    assert laws.truth("P-ok-CS") == cs_law.TRUTH[laws.CS_ESTIMAND]
    assert laws.CS_ESTIMAND == "ate_regimen[treated vs control, cause1 @ t=1.12]"
    assert laws.truth("P-ok-L1") == 1.25
    assert laws.mediation_bound(2_000) == pytest.approx(5 / (np.sqrt(2000) * np.log(2000)))


def test_the_true_mechanisms_are_the_laws() -> None:
    from tests.studies import _learner_assessment_laws as point_law
    from tests.studies import continuous_survival_law as cs_law

    frame = cs_law.sample(500, 123_457)
    x = frame[list(cs_law.BASELINE)].to_numpy(float)
    index = x[:, 0] - x[:, 1] + x[:, 2]
    np.testing.assert_allclose(laws.true_propensity("CS", x), 1 / (1 + np.exp(-index)))
    frame = point_law.draw_law("L1", 500, 123_457)
    x = frame[list(point_law.COVARIATES)].to_numpy(float)
    np.testing.assert_allclose(
        laws.true_propensity("L1", x), point_law.propensity(x[:, :4], x[:, 4:])
    )
    with pytest.raises(ValueError, match="no closed-form"):
        laws.true_propensity("S", x)
    assert laws.slow_k(2_000) == 10


def test_the_mediation_windows_and_the_k1_basis() -> None:
    """K1 changes h's window alone: law S's windows have distinct widths, h's is 5."""
    from cleverly.validation._learner_families import mediation_mechanisms

    frame = laws.draw("S", 123_458, 400)
    result = laws.fit("P-ok-M", frame, 1)
    widths = {m.name: np.asarray(m.x).shape[1] for m in mediation_mechanisms(result)}
    assert widths == {"g": 3, "q": 4, "h": laws.H_WIDTH, "r": 6}
    h = np.random.default_rng(0).normal(size=(1_000, 5))
    own = laws.mediation_own_input_basis(h)
    assert own.shape[1] < laws._default_basis(h).shape[1]
    r = np.random.default_rng(0).normal(size=(1_000, 6))
    np.testing.assert_array_equal(laws.mediation_own_input_basis(r), laws._default_basis(r))
    np.testing.assert_array_equal(laws.intercept_basis(h), np.ones((1_000, 1)))
    design = laws.l1_own_design_basis(np.random.default_rng(1).normal(size=(80, 6)))
    assert design.shape == (80, 1 + 5 + 10)


def test_the_one_rung_patch_is_undone() -> None:
    from cleverly.validation import _readings, _subsample_ladder

    before = (_subsample_ladder.ladder_fractions, _readings.subset_reading)
    with cells.one_rung() as recorded:
        assert _subsample_ladder.ladder_fractions(2_000) == (0.7,)
        _readings.subset_reading([1.0, 2.0, 1.5], std_error=0.5, n=100, m=70)
    assert len(recorded) == 1 and recorded[0]["m"] == 70
    assert (_subsample_ladder.ladder_fractions, _readings.subset_reading) == before


# ---- rules with failing witnesses ---------------------------------------------------------------


def test_the_level_gates_are_the_plans() -> None:
    """M1 of review D2: [31, 71] of 1,000, pass 0.9972, power 0.201 at 0.065, 0.222 at 0.035."""
    assert rules.LEVEL_RANGE == (31, 71) and rules.ORACLE_SETS == 1_000
    assert rules.level(31) and rules.level(71)
    assert not rules.level(30) and not rules.level(72)
    assert rules.level_probability() == pytest.approx(0.9972, abs=1e-4)
    assert rules.level_power(0.065) == pytest.approx(0.201, abs=1e-3)
    assert rules.level_power(0.035) == pytest.approx(0.222, abs=1e-3)
    assert rules.pilot_level_range() == rules.PILOT_LEVEL_RANGE == (7, 36)


def test_the_separation_rules_and_their_witnesses() -> None:
    assert rules.separation(10, 200, 172, 200)
    assert not rules.separation(10, 200, 171, 200)
    assert not rules.separation(165, 200, 180, 200)
    assert rules.ladder_separation(10, 200, 60, 200)
    assert not rules.ladder_separation(30, 200, 40, 200)
    assert rules.ladder_gated(0.99) and not rules.ladder_gated(0.989)
    assert not rules.ladder_gated(None)


def test_the_guards_cap_at_the_0999_predictive() -> None:
    cap = rules.adaptive_cap(8)
    assert cap is not None
    assert rules.adaptive_cap_probability(cap, 8) >= 0.999
    assert rules.adaptive_cap_probability(cap - 1, 8) < 0.999
    assert rules.adaptive_cap(20) is None


def test_the_m2_rule_and_the_comparison() -> None:
    assert rules.valid_adaptive(0.02, 0.01) and not rules.valid_adaptive(0.0201, 0.01)
    assert not rules.valid_adaptive(float("nan"), 0.01)
    assert rules.comparison("P-hSL", "P-ok-M", True) == "P-hSL"
    assert rules.comparison("P-hSL", "P-ok-M", False) == "P-ok-M"


def test_the_screen_picks_the_smallest_ratio_below_090() -> None:
    assert rules.se_candidate(dict(SCREEN.ratios)) == "P-se-CS-ii"
    assert rules.se_candidate({"P-se-CS-i": 0.91, "P-se-CS-ii": 0.95}) is None
    assert rules.se_candidate({"P-se-CS-i": float("nan"), "P-se-CS-iii": 0.7}) == "P-se-CS-iii"


def test_g9_entry_needs_the_upper_bound_below_one() -> None:
    rng = np.random.default_rng(3)
    psi = rng.normal(size=1_000)
    confirmed, bound = rules.g9_entry(psi, np.full(1_000, 0.8))
    assert confirmed and bound < 1
    # Mutation: an SE ratio of 0.97 at R = 1000 has its upper 99% bound above 1.
    assert not rules.g9_entry(psi, np.full(1_000, 0.97 * np.std(psi, ddof=1)))[0]
    assert not rules.g9_entry(psi[:1], np.ones(1))[0]


def test_the_pilot_stop_rules_and_k5s_response() -> None:
    fine = {
        "P-hdrop": 40,
        "P-gdrop-CS": 32,
        "P-gdrop-L1": 40,
        "oracle-M": 20,
        "oracle-CS": 7,
        "oracle-L1": 36,
        **dict.fromkeys(("K1", "K2", "K3", "K4", "K5", "K5'", "K6"), 0),
    }
    assert rules.pilot_stops(fine) == ([], False)
    for key, value in (("P-hdrop", 31), ("oracle-CS", 6), ("oracle-L1", 37), ("K1", 6)):
        assert len(rules.pilot_stops({**fine, key: value})[0]) == 1
    assert rules.pilot_stops({**fine, "K5": 6}) == ([], True)
    stops, replaced = rules.pilot_stops({**fine, "K5": 6, "K5'": 6})
    assert replaced and len(stops) == 1


def test_the_family_product_is_the_plans() -> None:
    """Plan 5.3: about 0.966 with every gate in, 0.976 with G9 printed, 0.986 with both printed,
    0.952 from the probe-only predictives."""
    nominal = rules.family_probabilities()
    assert rules.family_product(nominal) == pytest.approx(0.966, abs=1e-3)
    g9 = rules.family_probabilities(ladders={"G4": 0.99, "G9": None})
    assert rules.family_product(g9) == pytest.approx(0.976, abs=1e-3)
    both = rules.family_probabilities(ladders={"G4": 0.5, "G9": None})
    assert rules.family_product(both) == pytest.approx(0.986, abs=1e-3)
    probes = {"G2": (40, 40), "G6": (30, 30), "G10": (40, 40)}
    predictive = {gate: rules.uniform_predictive(*found) for gate, found in probes.items()}
    assert predictive["G6"] == pytest.approx(0.9886, abs=1e-4)
    assert rules.family_product({**nominal, **predictive}) == pytest.approx(0.952, abs=1e-3)
    # The pilot's figures replace the nominal 0.999; an unguarded cap leaves the guard out.
    pilot = {"G2": ((40, 40), (0, 40))}
    found = rules.family_probabilities(pilot, guards={"G3a": False})
    assert found["G2"] == pytest.approx(0.9992, abs=2e-4) and "G3a" not in found


def test_g2_holds_at_n_2000_on_statistical_merit() -> None:
    """The h witness flagged 45 of 60 data sets at n = 1000 and all 60 at 2000 (implementation
    review D2); with the probe's 40 of 40 at 2000, G2's 172-of-200 floor holds at 2000, and would
    not at 1000, so every law-S cell stays at n = 2000."""
    assert laws.MEDIATION_N == 2_000
    assert rules.uniform_predictive(100, 100) > 0.9999
    assert rules.uniform_predictive(45, 60) < 0.05


# ---- verdicts and printed columns on synthetic rows ---------------------------------------------


def _history(flagged: bool, target: str) -> dict[str, Any]:
    p = 0.001 if flagged else 0.6
    return {
        "status": "ran",
        "flagged": flagged,
        "pvalue": {target: p},
        "adjusted": {target: p},
        "ratio": {target: 3.0 if flagged else 1.0},
        "draws": 1599.0,
    }


def _errors(pipeline: str, scale: float = 1.0) -> dict[str, dict[str, float]]:
    return {role: {"l2": 0.01 * scale, "slope": 1.0} for role in laws.PIPELINES[pipeline].roles}


Samples = dict[tuple[str, str], list[dict[str, Any]]]

FAILING = {"P-hdrop", "P-gdrop-CS", "P-gdrop-L1"}


def _synthetic(rates: dict[str, float] | None = None, stage: str = study.DECLARED) -> Samples:
    """Readings at the plan's rates: each failing pipeline flagged, each valid one rarely."""
    rate = {"valid": 0.01, "failing": 0.97, "short": 0.6, "oracle": 0.05, **(rates or {})}
    rng = np.random.default_rng(0)
    samples: Samples = {key: [] for key in study.counts_of(stage)}

    def ok(key: Any, index: int, **row: Any) -> None:
        samples[key].append({"index": index, "key_seconds": 1.0, **row})

    for (kind, pipeline), total in study.counts_of(stage).items():
        for i in range(total):
            if kind in ("history", "history_small"):
                law = laws.law_of(pipeline)
                target = cells.TARGET[law]
                f = rng.random() < rate["failing" if pipeline in FAILING else "valid"]
                slope = properties.SLOPE_TARGET[law]
                controls = {
                    name: {**_history(False, target), "target_flagged": False}
                    for name in cells.CONTROLS.get(pipeline, {})
                }
                ok(
                    (kind, pipeline),
                    i,
                    psi=0.15 + 0.03 * rng.normal(),
                    se=0.03,
                    history=_history(f, target),
                    calibration={
                        "slopes": {slope: 1.0, "pseudo u[0]": 1.0},
                        "ses": {slope: 0.05, "pseudo u[0]": 0.03},
                        "critical": 2.8,
                        "flagged": [],
                    },
                    errors=_errors(pipeline),
                    **controls,
                )
            elif kind == "oracle":
                f = rng.random() < rate["oracle"]
                law = next(k for k, v in cells.ORACLES.items() if v == pipeline)
                ok(
                    (kind, pipeline),
                    i,
                    history=_history(False, cells.TARGET[law]),
                    target_rejected=bool(f),
                    family_rejected=False,
                )
            elif kind == "ladder":
                short = pipeline == "P-ins-M" or pipeline.startswith("P-se-CS")
                f = rng.random() < rate["short" if short else "valid"]
                rho = 1.5 if f else 1.0
                ok(
                    (kind, pipeline),
                    i,
                    psi=0.15,
                    se=0.03,
                    rho=rho,
                    scaled_rho=rho / 0.8,
                    fit_se=0.03,
                    recorded_se=0.03,
                    readings=1,
                    rung={"rho": rho, "pvalue": 1e-4 if f else 0.5, "failed": 0.0},
                )
            elif kind == "drift":
                ok(
                    (kind, pipeline),
                    i,
                    flagged=None,
                    values={"delta_0.5": 0.01, "delta_0.25": 0.02},
                    detail=["RMS change of out-of-fold predictions at f = 0.5: h 0.01."],
                )
            else:
                name = pipeline.split("@")[0]
                truth = laws.truth(name)
                ok(
                    (kind, pipeline),
                    i,
                    psi=truth + 0.03 * rng.normal(),
                    se=0.024 if name.startswith("P-se-CS") else 0.03,
                    errors=_errors(name),
                )
    return samples


def _rows(samples: Samples) -> pd.DataFrame:
    """The property rows the loop writes for ``samples``."""
    rows = [
        row
        for (kind, pipeline), found in samples.items()
        for reading in found
        for row in properties.key_rows(kind, pipeline, reading["index"], len(found), reading)
    ]
    return pd.DataFrame(rows, columns=list(REPLICATE_COLUMNS))


@pytest.fixture(scope="module")
def plan_rows() -> tuple[pd.DataFrame, Samples]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "SCREEN_RECORD", SCREEN)
        samples = _synthetic()
        return _rows(samples), samples


def test_every_rule_holds_at_the_plans_rates(
    screened: None, plan_rows: tuple[pd.DataFrame, Samples]
) -> None:
    rows, _ = plan_rows
    shown = properties.verdicts(rows, RECORD)
    expected = {
        *properties.LEVELS,
        *properties.DETECTIONS,
        *properties.GUARDS,
        *properties.CONTROLS,
        "G4",
        "G4'",
        "G9",
        "G9'",
    }
    assert set(shown) == expected
    failed = {name for name, verdict in shown.items() if verdict["passed"] is not True}
    assert not failed
    assert shown["G9"]["gated"] and shown["G9"]["entry"]["confirmed"]
    assert shown["K5"]["gated"] and not shown["K5'"]["gated"]


@pytest.mark.parametrize(
    ("rates", "rule"),
    [
        ({"failing": 0.5}, "G2"),
        ({"valid": 0.4}, "G3a"),
        ({"oracle": 0.09}, "G1"),
        ({"short": 0.02}, "G4"),
    ],
)
def test_each_rule_fails_on_its_defect(screened: None, rates: dict[str, float], rule: str) -> None:
    assert properties.verdicts(_rows(_synthetic(rates)), RECORD)[rule]["passed"] is False


def test_a_control_that_separates_fails(screened: None) -> None:
    samples = _synthetic()
    for reading in samples[("history", "P-hdrop")]:
        reading["K1"] = {**reading["K1"], "target_flagged": True}
    assert properties.verdicts(_rows(samples), RECORD)["K1"]["passed"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scaled_rho", lambda r: r["scaled_rho"] * 1.01),
        ("rung", lambda r: {**r["rung"], "rho": r["rung"]["rho"] * 1.01}),
        ("recorded_se", lambda r: r["recorded_se"] * 1.1),
        ("readings", lambda r: 2),
    ],
)
def test_the_scaled_rule_fails_when_a_reading_moves(screened: None, field: str, value: Any) -> None:
    samples = _synthetic()
    reading = samples[("ladder", "P-ins-M")][0]
    reading[field] = value(reading)
    assert properties.verdicts(_rows(samples), RECORD)["G4'"]["passed"] is False


def test_the_scaled_rule_flags_a_real_cell_whose_shipped_se_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutation witness of G4' on the real cell: the shipped reading at 1.1 times the SE
    raises the flag, and the honest cell does not."""
    honest = cells.ladder_sample("P-ins-M", 11, tool_seed=12, n=400)
    assert honest["readings"] == 1 and honest["refits"] == cells.LADDER_REFITS
    assert properties.flags("ladder", "P-ins-M", honest)[2] is False
    original = cells.one_rung
    monkeypatch.setattr(cells, "one_rung", lambda: original(se_factor=1.1))
    mutated = cells.ladder_sample("P-ins-M", 11, tool_seed=12, n=400)
    assert mutated["rho"] == pytest.approx(honest["rho"], rel=1e-12)
    assert properties.flags("ladder", "P-ins-M", mutated)[2] is True


def test_m2_moves_the_comparison(screened: None) -> None:
    """An adaptive h with more than twice P-ok-M's error is not the comparison of G2."""
    samples = _synthetic()
    assert properties.comparisons(_rows(samples))["G2"] == "P-hSL"
    for reading in samples[("direct", "P-hSL@2000")]:
        reading["errors"] = _errors("P-hSL", scale=2.5)
    rows = _rows(samples)
    assert properties.labels(rows)["P-hSL"]["valid_adaptive"] is False
    assert properties.comparisons(rows)["G2"] == "P-ok-M"
    assert properties.verdicts(rows, RECORD)["G2"]["comparison"] == "P-ok-M"


def test_g9_waits_for_its_entry(screened: None) -> None:
    samples = _synthetic()
    for reading in samples[("direct", "P-se-CS-ii@1000")]:
        reading["se"] = 0.0305
    shown = properties.verdicts(_rows(samples), RECORD)
    assert shown["G9"]["entry"]["confirmed"] is False and not shown["G9"]["gated"]


def test_g9s_cell_is_diagnostic_without_its_entry(
    monkeypatch: pytest.MonkeyPatch, screened: None
) -> None:
    """A G9 cell left unjudged by a failed entry is not a passed positive (study review S-m3)."""
    monkeypatch.setattr(study, "PILOT_RECORD", RECORD)
    chosen = study.chosen_candidate()
    samples = _synthetic()
    cell = f"{chosen}__upward"
    summary = properties.summarize_properties(_rows(samples))
    assert set(summary.loc[summary["cell"] == cell, "role"]) == {"positive"}
    for reading in samples[("direct", f"{chosen}@1000")]:
        reading["se"] = 0.0305
    summary = properties.summarize_properties(_rows(samples))
    assert set(summary.loc[summary["cell"] == cell, "role"]) == {properties.DIAGNOSTIC_ROLE}


def test_the_summary_writes_each_gated_verdict_on_its_cell(
    monkeypatch: pytest.MonkeyPatch, screened: None
) -> None:
    monkeypatch.setattr(study, "PILOT_RECORD", RECORD)
    summary = properties.summarize_properties(_rows(_synthetic({"failing": 0.5})))
    cell = summary.loc[summary["cell"] == "P-hdrop__history"]
    assert not cell["passed"].any() and set(cell["role"]) == {"positive"}
    assert summary.loc[summary["cell"] == "P-hdrop__K1", "passed"].all()
    # Without a record (a smoke) the guards, G4, G9 and K5' gate nothing.
    monkeypatch.setattr(study, "PILOT_RECORD", None)
    family = study.FAMILIES["history"]
    assert properties.role_of(family, "P-hSL__family") != "positive"
    assert properties.role_of(study.FAMILIES["ladder"], "P-ins-M__upward") != "positive"
    assert properties.role_of(family, "P-gdrop-L1__K5'") != "positive"


def test_every_printed_item_has_a_written_column(
    screened: None, plan_rows: tuple[pd.DataFrame, Samples]
) -> None:
    rows, samples = plan_rows
    printed = properties.printed(rows, samples)
    assert set(properties.PRINTED.values()) == set(printed)
    for item, column in properties.PRINTED.items():
        assert printed[column] not in (None, {}, []), item
    frame = properties.printed_frame(rows, samples, RECORD)
    expected = {*properties.PRINTED.values(), "family", "pipelines", "rules"}
    assert expected == set(frame["column"])
    assert all(json.loads(value) is not None for value in frame["value"])


def test_the_printed_items_are_the_plans() -> None:
    plan_items = {"C-M1": 7, "C-M2": 3, "C-M3": 1, "C-S1": 5, "C-S2": 1, "C-S3": 4, "C-P1": 4}
    found: dict[str, int] = {}
    for item in properties.PRINTED:
        head = item.split(":")[0]
        found[head] = found.get(head, 0) + 1
    assert all(found[cell] == count for cell, count in plan_items.items())


def test_the_pilot_and_screen_verdicts_read_the_rows(screened: None) -> None:
    samples = _synthetic({"failing": 1.0, "short": 0.8}, stage=study.PILOT)
    found = properties.pilot_verdicts(_rows(samples), samples)
    record = found["record"]
    assert found["stops"] == []
    assert record.separations["G2"][0] == (40, 40) or record.separations["G2"][0][1] == 40
    assert record.c1 is not None and record.g9 is not None and not record.k5_replaced
    assert set(found["seconds_per_key"]) == {f"{k} {p}" for k, p in samples}
    total = sum(study.counts_of(study.PILOT).values())
    assert found["pilot_cpu_hours"]["total"] == pytest.approx(total / 3600)
    screen = _synthetic(stage=study.SCREEN)
    verdict = properties.screen_verdicts(_rows(screen), screen)
    assert set(verdict["record"].ratios) == set(laws.SE_CANDIDATES)


# ---- the driver ---------------------------------------------------------------------------------


def test_the_stages_wait_for_their_records(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.canonical.learner_assessment_families import regenerate

    monkeypatch.setattr(study, "SCREEN_RECORD", None)
    monkeypatch.setattr(study, "PILOT_RECORD", None)
    with pytest.raises(SystemExit, match="follows the P-se-CS screen"):
        regenerate.main(["--pilot", "--output", "/tmp/never"])
    monkeypatch.setattr(study, "SCREEN_RECORD", SCREEN)
    for call in (
        lambda: properties.generate_property_artifacts(n_jobs=1),
        lambda: properties.generate_shard_rows((1, 4), n_jobs=1),
        lambda: study.draw_and_fit(replicates=study.PRIMARY_REPLICATES, n=study.N, n_jobs=1),
        lambda: regenerate.main(["--output", "/tmp/never"]),
        lambda: regenerate.main(["--shard", "1/4", "--output", "/tmp/never"]),
    ):
        with pytest.raises(SystemExit, match="follows the pilot"):
            call()
    # Mutation: with a record the gate opens.
    monkeypatch.setattr(study, "PILOT_RECORD", RECORD)
    assert study.require_pilot_record() is RECORD
    with pytest.raises(SystemExit, match="not several"):
        regenerate.main(["--screen", "--pilot", "--output", "/tmp/never"])


def test_a_resumed_loop_reuses_its_checkpoints(tmp_path: Path) -> None:
    # The loop's workers import the study afresh, so the keys are real (law L1's cheapest fit).
    keys = [("direct", "P-gdrop-L1@1000", i, 3, study.SMOKE) for i in range(3)]
    with replication.checkpoints(tmp_path), replication.recording(study.STUDY.implementation):
        first = properties.fit(keys, 1)
    files = sorted(tmp_path.rglob("*.pkl.gz"))
    assert len(files) == 3
    files[1].unlink()
    with replication.checkpoints(tmp_path), replication.recording(study.STUDY.implementation):
        again = properties.fit(keys, 1)
    assert len(sorted(tmp_path.rglob("*.pkl.gz"))) == 3
    rows, samples = properties.split(keys, again)
    assert rows.equals(properties.split(keys, first)[0])
    assert [reading["index"] for reading in samples[("direct", "P-gdrop-L1@1000")]] == [0, 1, 2]
    assert set(rows["cell"]) == set(study.cell_names("direct", "P-gdrop-L1@1000"))


def _stamp(directory: Path, stage: str, **fields: Any) -> Path:
    from tests.canonical.learner_assessment_families import regenerate

    directory.mkdir(parents=True)
    record = {"key": "k", "complete": True, "shard": "?", "index": 1, "total": 2, **fields}
    (directory / regenerate.stage_files(stage)["stamp"]).write_text(json.dumps(record))
    return directory


@pytest.mark.parametrize("stage", [study.SCREEN, study.PILOT])
def test_the_merge_refuses_a_gap_an_overlap_or_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from tests.canonical import regenerate as driver
    from tests.canonical.learner_assessment_families import regenerate

    monkeypatch.setattr(driver, "digest", lambda key: "k")
    refusals = regenerate.merge_refusals
    one = _stamp(tmp_path / "a", stage, index=1)
    two = _stamp(tmp_path / "b", stage, index=2)
    assert refusals(stage, [one, two], {}) == []
    assert "gap" in refusals(stage, [one], {})[0]
    twin = _stamp(tmp_path / "c", stage, index=1)
    assert any("overlap" in r for r in refusals(stage, [one, twin, two], {}))
    other = _stamp(tmp_path / "d", stage, index=2, key="other")
    assert any("another resume key" in r for r in refusals(stage, [one, other], {}))
    cut = _stamp(tmp_path / "e", stage, index=2, complete=False)
    assert any("incomplete" in r for r in refusals(stage, [one, cut], {}))
    assert f"no {stage}.json" in refusals(stage, [tmp_path], {})[0]


def test_the_stage_shards_cover_every_key_once(screened: None) -> None:
    from tests.canonical.learner_assessment_families import regenerate

    for stage in (study.SCREEN, study.PILOT):
        keys = regenerate.stage_keys(stage, 1.0, None)
        parts = [regenerate.stage_keys(stage, 1.0, (k, 3)) for k in range(1, 4)]
        assert sorted(key for part in parts for key in part) == sorted(keys)
        assert {key[4] for key in keys} == {stage}
        assert {key[4] for key in regenerate.stage_keys(stage, 0.01, None)} == {study.SMOKE}


def test_the_level_ranges_are_two_sided_binomial() -> None:
    """[31, 71] is not a 99% range but a widened one (M1 of review D2); the pilot's is 99.9%."""
    assert int(stats.binom.ppf(0.005, 1000, 0.05)) > rules.LEVEL_RANGE[0]


def test_the_screen_record_is_the_committed_screens() -> None:
    """SCREEN_RECORD is the record the committed screen gives, chosen by the declared rule."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "learner_assessment_families"
    verdicts = json.loads((folder / "screen" / "screen-verdicts.json").read_text())
    assert repr(study.SCREEN_RECORD) == verdicts["record"]
    assert verdicts["lost_keys"] == 0
    stamp = json.loads((folder / "screen" / "screen.json").read_text())
    assert stamp["complete"] and stamp["head"].startswith("42ffad19")
    record = study.SCREEN_RECORD
    assert record is not None
    # The declared rule: the smallest SE ratio below 0.90, else none.
    below = {name: ratio for name, ratio in record.ratios.items() if ratio < 0.90}
    assert record.chosen == (min(below, key=below.__getitem__) if below else None)


def test_the_pilot_record_is_the_committed_pilots() -> None:
    """PILOT_RECORD is the record the committed, merged pilot gives, with no stop and no loss."""
    folder = study.PILOT_DIRECTORY
    verdicts = json.loads((folder / "pilot-verdicts.json").read_text())
    assert repr(study.PILOT_RECORD) == verdicts["record"]
    assert verdicts["stops"] == [] and verdicts["lost_keys"] == 0
    assert verdicts["family"]["product"] >= 0.95
    for shard in (1, 2):
        stamp = json.loads((folder / f"shard-{shard}-pilot.json").read_text())
        assert stamp["complete"] and stamp["head"].startswith("1f2cac59")
    rows = pd.read_csv(folder / "pilot-replicates.csv")
    assert len(rows.drop_duplicates(["property", "cell", "replicate"])) == len(rows)


# ---- the committed run's truths ------------------------------------------------------------------


def _committed_truth(family: str, cell: str) -> float:
    """The truth a committed row must carry: the law's quadrature or closed-form truth on a
    direct-simulation estimate, 1 on a calibration slope, 0 on a flag or an error."""
    pipeline, name = cell.split("__", 1)
    if family == study.FAMILIES["direct"] and name.startswith("n"):
        return laws.truth(pipeline)
    if name.startswith("calslope["):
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
    # Deliberate mutation: law S's truth on a law CS or L1 direct row, or a flag's 0 on a slope.
    direct = study.FAMILIES["direct"]
    assert not np.isclose(
        _committed_truth(direct, "P-ok-CS__n1000"), _committed_truth(direct, "P-hSL__n2000")
    )
    assert not np.isclose(
        _committed_truth(direct, "P-ok-L1__n1000"), _committed_truth(direct, "P-ok-CS__n1000")
    )
    history = study.FAMILIES["history"]
    assert _committed_truth(history, "P-ok-M__calslope[h]") != _committed_truth(
        history, "P-ok-M__error[h]"
    )


# ---- the controls the clause search cannot perturb ------------------------------------------------

#: The gated-to-fail controls that flag no data set on the committed rows, so no perturbation of a
#: row moves their count and the clause search finds no witness.
UNPERTURBED_CONTROLS = {
    rule: (study.FAMILIES["history"], f"{pipeline}__{rule}")
    for rule, (pipeline, _) in properties.CONTROLS.items()
    if rule in ("K2", "K3", "K4", "K6")
}


def control_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind K2, K3, K4 and K6: the differential's rows of the study (its committed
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
    """Each control passes on the committed rows and alone decides a failure on its flagged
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
