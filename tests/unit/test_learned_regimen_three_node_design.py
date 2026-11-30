"""The declared constants of ``learned-regimen-ltmle-three-node``, recomputed without a run.

Each number here was fixed before any registered run (plan ``rows/X11/plan-b2.md`` rev 8,
section 5). The law readings integrate through the study law module; the limit readings fit the
declared learners on the seeded exact-mean limit samples. The pilot readings and the sizing rules
that read them are pinned. The declared seeds are only computed, never drawn from.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.canonical import learned_rule_run
from tests.studies import _learned_regimen_k3_law as law
from tests.studies import learned_regimen_ltmle_three_node as study
from tests.studies import learned_regimen_ltmle_three_node_properties as properties
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("learned_regimen_three_node_design")

base = law.base

#: The pinned limit readings of each cell's learner (plan section 5's table).
READINGS = {
    "declared": {
        "treated": (0.4835, 0.4964, 0.4948),
        "near": (0.0138, 0.0065, 0.0),
        "agreement": (0.999, 0.9999, 1.0),
        "value": 0.8773,
        "bound": 1.0156,
        "bias_units": -0.1879,
        "reads_later": (0.156, 0.1199),
    },
    "squared_w1": {
        "treated": (0.5, 0.5, 0.4986),
        "near": (0.0, 0.0162, 0.0251),
        "agreement": (1.0, 1.0, 1.0),
        "value": 0.6776,
        "bound": 1.594,
        "bias_units": 3.5203,
        "reads_later": (0.3155, 0.0),
    },
}


# ----------------------------------------------------------------------------- the law


def test_the_optimal_rules_and_the_static_gap() -> None:
    """The optimal value and the bound that sizes the noise control; the best static regimen
    0.248 below it (gate 0.05); the node-3 rule reading each prefix bit (gate 10%)."""
    readings = law.optimal_readings()
    assert readings["value"] == pytest.approx(0.8780, abs=1e-4)
    assert readings["bound"] == pytest.approx(study.EFFICIENCY_BOUNDS[law.LAW], abs=1e-6)
    assert readings["static_gap"] == pytest.approx(0.2481, abs=1e-4)
    assert readings["static_gap"] >= 0.05
    assert readings["prefix_a1"] == pytest.approx(0.128, abs=2e-3)
    assert readings["prefix_a2"] == pytest.approx(0.126, abs=2e-3)
    assert min(readings["prefix_a1"], readings["prefix_a2"]) >= 0.10


@pytest.mark.parametrize("pseudo", ["declared", "squared_w1"])
def test_each_cells_limit_meets_the_gates(pseudo: str) -> None:
    """Treated share in [0.25, 0.75], near-tie mass at most 6%, the two limit samples agreeing
    on at least 99.5%, at every node; the pinned value, bound and plug-in bias."""
    readings = law.design_readings(pseudo)
    pinned = READINGS[pseudo]
    for key in ("treated", "near", "agreement", "reads_later"):
        assert readings[key] == pytest.approx(pinned[key], abs=2e-3), key
    for key, tolerance in (("value", 1e-3), ("bound", 2e-3), ("bias_units", 0.05)):
        assert readings[key] == pytest.approx(pinned[key], abs=tolerance), key
    assert all(0.25 <= share <= 0.75 for share in readings["treated"])
    assert max(readings["near"]) <= 0.06
    assert min(readings["agreement"]) >= 0.995


def test_the_declared_cell_reads_the_later_rules() -> None:
    """Treat-all at node 3 moves the declared node-2 limit rule, and treat-all at nodes 2 and 3
    the node-1 rule, each on at least 10% of the mass at risk. ``squared_w1``'s node-1 rule
    moves on 0.0% and is reported only (plan section 5)."""
    assert min(law.design_readings("declared")["reads_later"]) >= 0.10


def test_the_misspecified_plug_in_is_biased_in_the_limit() -> None:
    """``targeting_necessity`` has a limit bias to remove: at least 2 units of
    ``sqrt(V_eff / n)``; the declared learners' limit bias is about 0."""
    assert law.design_readings("squared_w1")["bias_units"] >= 2.0
    assert abs(law.design_readings("declared")["bias_units"]) < 0.5


def test_cumulative_positivity() -> None:
    """The probability of following a triple and staying observed, against LTMLE's default
    bound of 0.01 on that product (plan section 5, review 6 m2)."""
    readings = law.positivity_readings()
    assert readings["all_paths"] == pytest.approx(0.0161, abs=1e-4)
    assert readings["declared"] == pytest.approx(0.0396, abs=2e-3)
    assert readings["squared_w1"] == pytest.approx(0.0202, abs=2e-3)
    assert readings["squared_w1_below"] == pytest.approx(0.032, abs=5e-3)
    assert min(readings.values()) > 0.01


def test_the_declared_n() -> None:
    """The smallest multiple of 400 at or above 2,000 at which some fold leaves a last-node
    stratum with fewer than 150 training rows, with probability at most 0.01 (2,000
    replicates)."""
    assert law.STRATUM_FLOOR == 150
    assert law.sparse_stratum_probability(2_800, 2_000, 20271981) > 0.01
    assert law.sparse_stratum_probability(3_200, 2_000, 20271981) <= 0.01
    assert study.PRIMARY_N == properties.CALIBRATION_N == study.STUDY.n == law.DECLARED_N == 3_200


# ------------------------------------------------------------------------- the record


def test_the_cells() -> None:
    assert study.SCENARIOS == {"three_node": ("ey_regimen[learned regimen]",)}
    assert study.PROPERTY_CELLS == {
        "interval_calibration": (
            "three_node__declared",
            "three_node__shrunken_se_control",
            "three_node__noise_control",
        ),
        "conservative_coverage": (
            "squared_w1_three_node__declared",
            "squared_w1_three_node__shrunken_coverage_control",
        ),
        "targeting_necessity": (
            "squared_w1_three_node__targeted",
            "squared_w1_three_node__untargeted",
            "three_node__targeted",
            "three_node__untargeted",
        ),
        "fold_locality": ("three_node__fold_local", "three_node__validation_rows"),
    }
    assert properties.SHRUNKEN_SE_FACTOR == study.COVERAGE_SHRINK == 0.80
    assert properties.TARGETING_DISPLACEMENT == properties.FOLD_LOCALITY_DISPLACEMENT == 0.5
    assert study.STUDY.truth_varies_by_replicate
    assert not study.STUDY.calibration_efficiency_ratio
    assert study.STUDY.publication_policy == "gated"
    assert properties.DRAW_LEARNERS == {
        ("interval_calibration", "three_node"): "declared",
        ("conservative_coverage", "squared_w1_three_node"): "squared_w1",
        ("targeting_necessity", "squared_w1_three_node"): "squared_w1",
        ("targeting_necessity", "three_node"): "declared",
        ("fold_locality", "three_node"): "declared",
    }
    for draw in properties.PROPERTY_DRAWS:
        assert draw.law == study.PRIMARY_SCENARIO


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)


def test_the_declared_gates_are_read() -> None:
    from tests.studies.evidence import property_verdicts

    families = set().union(*(rule.families for rule in properties.PROPERTY_RULES))
    assert families == set(study.PROPERTY_CELLS)
    assert property_verdicts.SE_CONTROL_SIDES["shrunken_se_control"] == "below"
    assert law.EXACTNESS_TOLERANCE == 1e-8
    assert properties.TARGETING_NECESSITY.labels == study.NECESSITY_LABELS
    assert properties.FOLD_LOCALITY.arms == study.LOCALITY_ARMS
    assert properties.FOLD_LOCALITY.truth_varies and properties.TARGETING_NECESSITY.truth_varies


# --------------------------------------------------------------------------- the seeds

#: The pilot labels and the draws each drew (``rows/X11/scripts/b2-pilot/pilot.py`` in the
#: plans repository): draw ``i``'s sample seed is the first word of
#: ``SeedSequence([label, i])``.
PILOT_LABELS = {20271961: 400, 20271962: 400, 20271963: 1_600, 20271965: 100, 20271966: 1_600}


def _other_studies() -> list[Any]:
    return [record for record in registered() if record.slug != study.STUDY.slug]


def _x11_modules() -> list[tuple[Any, Any]]:
    from tests.unit.test_learned_rule_optimal_value_design import _x11_modules as modules

    return [pair for pair in modules() if pair[0].STUDY.slug != study.STUDY.slug]


def test_the_record_seeds_are_unused() -> None:
    from tests.studies import learned_regimen_ltmle as two_node
    from tests.studies import learned_rule_cvtmle_boundary as boundary
    from tests.studies import learned_rule_optimal_value as optimal

    others = {record.seed for record in _other_studies()} | {
        record.resampling_seed for record in _other_studies() if record.resampling_seed is not None
    }
    for module in [*(m for m, _ in _x11_modules()), boundary, optimal, two_node]:
        others |= {module.SEED, module.RESAMPLING_SEED}
    assert study.SEED not in others and study.RESAMPLING_SEED not in others
    assert study.SEED not in PILOT_LABELS and study.RESAMPLING_SEED not in PILOT_LABELS


def test_the_named_streams_are_distinct_from_every_registered_study() -> None:
    labels = [
        ("root_n_rate", "empirical_sd"),
        ("interval_calibration", "correctly_specified"),
        ("performance", "cleverly", "binary", "ate"),
        ("equivalence", "binary", "ate"),
    ]
    records = {record.slug: record for record in _other_studies()}
    records.update({module.STUDY.slug: module.STUDY for module, _ in _x11_modules()})
    records[study.STUDY.slug] = study.STUDY
    seeds = [stream_seed(record, *label) for record in records.values() for label in labels]
    assert len(set(seeds)) == len(seeds)


def test_rule_l3_keeps_every_label() -> None:
    assert set(properties.suffixes(study.STUDY).values()) == {()}


def _own_sample_seeds() -> set[int]:
    return base.declared_sample_seeds(
        study.STUDY,
        study.PRIMARY_REPLICATES,
        properties.PROPERTY_DRAWS,
        properties.suffixes(study.STUDY),
    )


def test_the_sample_seeds_are_distinct() -> None:
    total = study.PRIMARY_REPLICATES + sum(draw.replicates for draw in properties.PROPERTY_DRAWS)
    assert len(_own_sample_seeds()) == total


def test_no_sample_seed_is_another_x11_studys() -> None:
    own = _own_sample_seeds()
    declared = learned_rule_run.declared_sample_seeds()
    assert own <= declared
    assert own & _other_x11_seeds() == set()


def _other_x11_seeds() -> set[int]:
    from tests.studies import learned_regimen_ltmle as two_node
    from tests.studies import learned_regimen_ltmle_properties as two_node_properties

    others = base.declared_sample_seeds(
        two_node.STUDY,
        two_node.PRIMARY_REPLICATES,
        two_node_properties.PROPERTY_DRAWS,
        two_node_properties.suffixes(two_node.STUDY),
    )
    from tests.studies import learned_rule_cvtmle_boundary as boundary
    from tests.studies import learned_rule_optimal_value as optimal
    from tests.studies import learned_rule_optimal_value_properties as optimal_properties

    others |= base.declared_sample_seeds(boundary.STUDY, boundary.PRIMARY_REPLICATES, (), {})
    for module, module_properties in [*_x11_modules(), (optimal, optimal_properties)]:
        others |= base.declared_sample_seeds(
            module.STUDY,
            module.PRIMARY_REPLICATES,
            module_properties.PROPERTY_DRAWS,
            module_properties.suffixes(module.STUDY),
        )
    return others


#: The candidates refused before 20271989, each with the number of declared sample seeds of another
#: X11 study it would draw at the declared counts. A later X11 study can only add to them.
REFUSED_CANDIDATES = {
    20271971: 2,
    20271973: 3,
    20271975: 5,
    20271977: 3,
    20271979: 5,
    20271981: 3,
    20271983: 2,
    20271985: 1,
    20271987: 2,
}


def test_the_first_seed_candidates_were_refused() -> None:
    import dataclasses

    others = _other_x11_seeds()
    for seed, clashes in REFUSED_CANDIDATES.items():
        record = dataclasses.replace(study.STUDY, seed=seed, resampling_seed=seed + 1)
        seeds = base.declared_sample_seeds(
            record,
            study.PRIMARY_REPLICATES,
            properties.PROPERTY_DRAWS,
            properties.suffixes(record),
        )
        assert len(seeds & others) >= clashes, seed
    assert max(REFUSED_CANDIDATES) + 2 == study.SEED
    assert study.RESAMPLING_SEED == study.SEED + 1


def test_the_smoke_record_draws_no_declared_seed() -> None:
    smoke = base.smoke_record(study.STUDY)
    seeds = {replicate_seed(smoke, s, r) for s in smoke.scenarios for r in range(32)}
    declared = learned_rule_run.declared_sample_seeds()
    assert not seeds & declared
    # The deliberate mutation: the declared record run as a smoke would draw a declared seed.
    assert replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, 0) in declared


def test_no_pilot_seed_is_a_declared_seed() -> None:
    declared = learned_rule_run.declared_sample_seeds()
    records = {record.seed for record in registered()} | {
        record.resampling_seed for record in registered() if record.resampling_seed is not None
    }
    for label, draws in PILOT_LABELS.items():
        assert label not in records and label not in (study.SEED, study.RESAMPLING_SEED)
        drawn = {int(np.random.SeedSequence([label, i]).generate_state(2)[0]) for i in range(draws)}
        assert not drawn & declared, label


# ---------------------------------------------------------------------------- the sizing

#: The pilot's readings (``rows/X11/scripts/b2-pilot/readings.py`` on the 4,400 rows of
#: ``pilot.jsonl``; no failed fit and no solver warning, rule L4 on every row). ``three_node``
#: pools the 400 paired draws of label 20271961 with the 1,600 of 20271963, and
#: ``squared_w1_three_node`` the 400 of 20271962 with the 1,600 of 20271966; the locality family
#: reads its own pilot. Each bias is in its own arm's SD, each displacement in positive-arm SDs.
#: A positive's coverage reads the reported range-logit interval; a control's coverage reads the
#: symmetric Wald interval at SE x 0.80, as the study builds it.
PILOT = {
    "three_node": ({"ratio": 1.01526, "bias": 0.003521, "coverage": 0.9605}, 2_000),
    "squared_w1_three_node": (
        {"ratio": 0.982186, "bias": -0.04418, "coverage": 0.941, "control_coverage": 0.8725},
        2_000,
    ),
}
PILOT_CONTROLS = {"shrunken": (0.812208, 0.8845), "noise": (0.750938, 0.856)}
PILOT_NECESSITY = {
    "squared_w1_three_node": (
        {"positive": -0.04418, "control": 4.591045, "displacement": 3.23967},
        2_000,
    ),
    "three_node": ({"positive": 0.003521, "control": 1.060941, "displacement": 0.90485}, 2_000),
}
PILOT_LOCALITY = ({"positive": -0.011423, "control": 4.835062, "displacement": 6.280534}, 400)
#: The mean seconds per fit, harness included, of label 20271966 (4 processes on 4 cores, so
#: CPU-seconds per fit; the earlier labels ran 5 processes on 4 cores).
PILOT_SECONDS = 4.27


def _design() -> Any:
    from tests.unit import test_learned_regimen_ltmle_design as rules

    return rules


def test_the_primary_count() -> None:
    rules = _design()
    reading, pilot = PILOT["three_node"]

    def passes(replicates: int) -> float:
        return rules.bias_pass(reading["bias"], replicates, pilot) * rules.floor_pass(
            reading["coverage"], replicates, study.STUDY.margins.coverage_floor, pilot
        )

    assert study.PRIMARY_REPLICATES == rules._smallest(passes) == 1_200
    assert passes(1_200) > 0.999


def test_the_calibration_count() -> None:
    """The predictive per-cell rule on the 2,000 pooled draws gives 7,200 (0.950); with the
    readings as known it passes at 0.9998. On the first 400 draws alone no count reached 0.95, and
    the at-target count (2,800) had a plug-in pass of 0.893, under 0.90, so the arm's pilot was
    extended."""
    rules = _design()
    reading, pilot = PILOT["three_node"]
    count = properties.CALIBRATION_REPLICATES
    assert count == rules._smallest(lambda r: rules.calibration_pass(r, reading, pilot)) == 7_200
    assert rules.calibration_pass(count, reading, pilot) == pytest.approx(0.950, abs=1e-3)
    assert rules.calibration_pass(count, reading, None) > 0.999


def test_the_controls_fail_at_the_declared_count() -> None:
    rules = _design()
    _, pilot = PILOT["three_node"]
    for ratio, coverage in PILOT_CONTROLS.values():
        assert rules.control_pass(ratio, properties.CALIBRATION_REPLICATES, pilot) > 0.999
        assert ratio < study.STUDY.margins.calibration_se_ratio[0]
        assert coverage < study.STUDY.margins.calibration_coverage[0]


def test_the_coverage_count() -> None:
    """The predictive per-cell rule on the 2,000 ``squared_w1_three_node`` draws gives 4,800
    (0.958); the binding leg is the positive's coverage floor. On the first 400 draws alone the
    rule passed only 0.67 at 2,000 (study design review S1)."""
    rules = _design()
    reading, pilot = PILOT["squared_w1_three_node"]
    floor = study.STUDY.margins.calibration_coverage[0]

    def passes(replicates: int, pilot: int | None = pilot) -> float:
        return (
            rules.bias_pass(reading["bias"], replicates, pilot)
            * rules.floor_pass(reading["coverage"], replicates, floor, pilot)
            * rules.ceiling_pass(reading["control_coverage"], replicates, floor, pilot)
        )

    count = properties.COVERAGE_REPLICATES
    assert count == rules._smallest(passes) == 4_800
    assert passes(count) == pytest.approx(0.958, abs=1e-3)
    assert passes(count, None) > 0.999


def _family_pass() -> float:
    """The chance that every gated cell passes, as the product of the cells' predictive passes."""
    rules = _design()
    reading, pilot = PILOT["three_node"]
    margins = study.STUDY.margins
    primary = rules.bias_pass(reading["bias"], study.PRIMARY_REPLICATES, pilot) * rules.floor_pass(
        reading["coverage"], study.PRIMARY_REPLICATES, margins.coverage_floor, pilot
    )
    calibration = rules.calibration_pass(properties.CALIBRATION_REPLICATES, reading, pilot)
    squared, spilot = PILOT["squared_w1_three_node"]
    count = properties.COVERAGE_REPLICATES
    floor = margins.calibration_coverage[0]
    coverage = (
        rules.bias_pass(squared["bias"], count, spilot)
        * rules.floor_pass(squared["coverage"], count, floor, spilot)
        * rules.ceiling_pass(squared["control_coverage"], count, floor, spilot)
    )
    paired = 1.0
    for necessity, npilot in PILOT_NECESSITY.values():
        paired *= rules.paired_pass(necessity, properties.NECESSITY_REPLICATES, npilot)
    locality, lpilot = PILOT_LOCALITY
    paired *= rules.paired_pass(locality, properties.LOCALITY_REPLICATES, lpilot)
    return primary * calibration * coverage * paired


def test_the_family_pass() -> None:
    """Every gated cell passes together with probability about 0.91 (review S1 asked for the
    product; the cells' draws are disjoint, so the product is the family's chance)."""
    assert _family_pass() == pytest.approx(0.907, abs=1e-3)


def test_the_paired_counts() -> None:
    rules = _design()
    for label, (reading, pilot) in PILOT_NECESSITY.items():
        count = rules._smallest(
            lambda r, reading=reading, pilot=pilot: rules.paired_pass(reading, r, pilot)
        )
        assert properties.NECESSITY_REPLICATES == count == 1_200, label
        assert rules.paired_pass(reading, 1_200, pilot) > 0.98, label
    assert set(PILOT_NECESSITY) == set(study.NECESSITY_LABELS)
    reading, pilot = PILOT_LOCALITY
    assert (
        properties.LOCALITY_REPLICATES
        == rules._smallest(lambda r: rules.paired_pass(reading, r, pilot))
        == 1_200
    )
    assert rules.paired_pass(reading, 1_200, pilot) > 0.99


def test_the_budget() -> None:
    """18,000 fits (``fold_locality`` fits twice per draw), about 21 CPU-hours at the pilot's
    rate."""
    fits = (
        study.PRIMARY_REPLICATES
        + properties.CALIBRATION_REPLICATES
        + properties.COVERAGE_REPLICATES
        + len(study.NECESSITY_LABELS) * properties.NECESSITY_REPLICATES
        + 2 * properties.LOCALITY_REPLICATES
    )
    assert fits == 18_000
    assert fits * PILOT_SECONDS / 3600 == pytest.approx(21.4, abs=0.1)
