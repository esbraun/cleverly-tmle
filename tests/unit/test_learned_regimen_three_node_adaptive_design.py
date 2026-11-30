"""The declared constants of ``learned-regimen-ltmle-three-node-adaptive``, recomputed without a run.

Each number here was fixed before any registered run (plan ``rows/X11/plan-b2.md`` rev 10,
section 5b). The pilot readings and the sizing rules that read them are pinned; the sieve
learners are checked against scikit-learn and against the law; the declared seeds are only
computed, never drawn from.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from tests.canonical import learned_rule_run
from tests.studies import _learned_regimen_k3_law as law
from tests.studies import learned_regimen_ltmle_three_node_adaptive as study
from tests.studies import learned_regimen_ltmle_three_node_adaptive_properties as properties
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("learned_regimen_three_node_adaptive_design")

base = law.base


# --------------------------------------------------------------------------- the learners


def _sample(n: int = 3_200, seed: int = 7) -> pd.DataFrame:
    return law.draw(n, seed)


def test_the_sieves_read_their_basis_off_the_data() -> None:
    frame = _sample()
    x = frame[["W1", "W2"]].to_numpy()
    model = law.SieveLogistic().fit(x, frame["A1"].to_numpy())
    assert model.continuous_ == [0] and model.binary_ == [1]
    assert model.interior_knots_ == int(np.floor(len(x) ** law.SIEVE_RATE)) == 5
    assert np.allclose(model.knots_[0], np.quantile(x[:, 0], np.linspace(0, 1, 7)[1:-1]))
    smaller = law.SieveLogistic().fit(x[:200], frame["A1"].to_numpy()[:200])
    assert smaller.interior_knots_ == 2


def test_the_hand_computed_predictions_are_scikit_learns() -> None:
    """The fast path the integrator reads equals the scikit-learn fit on the same design."""
    frame = _sample()
    x = frame[["W1", "W2"]].to_numpy()
    y = frame["A1"].to_numpy()
    classifier = law.SieveLogistic().fit(x, y)
    design = classifier.scaler_.transform(classifier._design(x))
    reference = LogisticRegression(C=law.SIEVE_C, max_iter=2000).fit(design, y)
    assert np.abs(classifier.predict_proba(x) - reference.predict_proba(design)).max() < 1e-12
    rows = frame["C1"].to_numpy() == 1
    x2 = frame.loc[rows, ["W1", "W2", "L2"]].to_numpy()
    target = np.asarray(frame.loc[rows, "W1"] ** 2 + frame.loc[rows, "L2"], dtype=float)
    regression = law.SieveRegression().fit(x2, target)
    design2 = regression.scaler_.transform(regression._design(x2))
    expected = Ridge(alpha=law.SIEVE_ALPHA).fit(design2, target).predict(design2)
    assert np.abs(regression.predict(x2) - expected).max() < 1e-10


def test_the_tensor_sieve_gives_each_binary_cell_its_own_spline() -> None:
    """A target whose W1 shape differs by cell: the tensor sieve fits it, the additive one
    cannot (the deliberate control)."""
    rng = np.random.default_rng(3)
    w1 = rng.uniform(-1, 1, 4_000)
    w2 = rng.binomial(1, 0.5, 4_000).astype(float)
    target = np.where(w2 == 1, np.sin(3 * w1), -(w1**2))
    x = np.column_stack([w1, w2])
    tensor = law.SieveRegression().fit(x, target)
    assert np.sqrt(np.mean((tensor.predict(x) - target) ** 2)) < 0.01
    additive = Ridge().fit(np.column_stack([w1, w1**2, w1**3, w2]), target)
    residual = additive.predict(np.column_stack([w1, w1**2, w1**3, w2])) - target
    assert np.sqrt(np.mean(residual**2)) > 0.1


def test_the_classifier_is_close_to_the_law() -> None:
    frame = law.draw(40_000, 11)
    x = frame[["W1", "W2"]].to_numpy()
    fitted = law.SieveLogistic().fit(x, frame["A1"].to_numpy()).predict_proba(x)[:, 1]
    assert np.sqrt(np.mean((fitted - law.g1(x[:, 0], x[:, 1])) ** 2)) < 0.01


def test_the_cell_resolves_every_nuisance_to_a_sieve() -> None:
    estimator = law.estimator(study.LEARNER, 0)
    assert isinstance(estimator.outcome_learner, law.SieveLogistic)
    assert isinstance(estimator.pseudo_learner, law.SieveRegression)
    assert isinstance(estimator.treatment_learner, law.SieveLogistic)
    assert isinstance(estimator.censoring_learner, law.SieveLogistic)
    assert law.outcome_factory(study.LEARNER) is law.SieveLogistic
    # The parent's cells keep their committed learners.
    for pseudo in ("declared", "squared_w1"):
        assert law.outcome_factory(pseudo) is law.outcome_learner
        assert law.nuisance_factory(pseudo) is law.nuisance_learner


def test_the_true_follow_probability_is_the_laws_product() -> None:
    frame = _sample(400, 5)
    truth = law.true_follow_probability(frame)
    row = frame.iloc[0]
    g = law.g1(row.W1, row.W2)
    first = (g if row.A1 == 1 else 1 - g) * law.c1(row.W1)
    assert truth[1][0] == pytest.approx(float(first))
    assert np.all(
        np.diff(np.column_stack([truth[1], truth[2], truth[3]]), axis=1)[~np.isnan(truth[3])] <= 0
    )


def test_the_nuisance_error_reads_the_fits_own_weights() -> None:
    """The weight error is small with the correct parametric models and moves when the clever
    covariate is perturbed (the deliberate mutation)."""
    frame = _sample(3_200, 9)
    result = law.fit(frame, "declared", 3)
    errors = law.weight_errors(result, frame)
    assert set(errors) == set(law.WEIGHT_ERROR_COLUMNS)
    assert all(0 < value < 0.2 for value in errors.values())
    (regimen_fit,) = result.fits.values()
    step = regimen_fit.steps[0]
    original = np.asarray(step.clever).copy()
    try:
        object.__setattr__(step, "clever", original * 1.5)
        moved = law.weight_errors(result, frame)
    finally:
        object.__setattr__(step, "clever", original)
    key = f"weight_log_rmse_{int(step.time)}"
    assert moved[key] > errors[key] + 0.3


# ----------------------------------------------------------------------------- the cells


def test_the_cells() -> None:
    assert study.SCENARIOS == {"adaptive_three_node": ("ey_regimen[learned regimen]",)}
    assert study.PROPERTY_CELLS == {
        "interval_calibration": (
            "adaptive_three_node__adaptive",
            "adaptive_three_node__shrunken_se_control",
            "adaptive_three_node__noise_control",
        ),
    }
    assert properties.SHRUNKEN_SE_FACTOR == 0.80
    assert study.PRIMARY_N == law.DECLARED_N == 3_200
    assert study.STUDY.truth_varies_by_replicate
    assert not study.STUDY.calibration_efficiency_ratio
    assert study.STUDY.publication_policy == "gated"
    assert (*law.HARNESS_COLUMNS, *law.WEIGHT_ERROR_COLUMNS) == study.HARNESS_COLUMNS
    for draw in properties.PROPERTY_DRAWS:
        assert draw.law == study.PRIMARY_SCENARIO


def test_the_noise_bound_is_the_parents() -> None:
    from tests.studies import learned_regimen_ltmle_three_node as parent

    assert {
        "adaptive_three_node": parent.EFFICIENCY_BOUNDS["three_node"]
    } == study.EFFICIENCY_BOUNDS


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


# --------------------------------------------------------------------------- the seeds

#: The pilot labels and the draws each drew (``rows/X11/scripts/b2-adaptive-pilot/pilot.py`` in
#: the plans repository; 20271997 is the parametric weight-error reference, ``reference.py``): draw
#: ``i`` of label ``l`` has sample seed ``(1000 l + i) mod 2**32``.
PILOT_LABELS = {20271991: 400, 20271993: 1_600, 20271995: 2_000, 20271997: 200}


def _pilot_seeds(label: int, draws: int) -> set[int]:
    return {(label * 1_000 + i) % 2**32 for i in range(draws)}


def _other_studies() -> list[Any]:
    return [record for record in registered() if record.slug != study.STUDY.slug]


def _x11_modules() -> list[tuple[Any, Any]]:
    from tests.unit.test_learned_rule_optimal_value_design import _x11_modules as modules

    return [pair for pair in modules() if pair[0].STUDY.slug != study.STUDY.slug]


def _other_x11_seeds() -> set[int]:
    from tests.studies import learned_regimen_ltmle as two_node
    from tests.studies import learned_regimen_ltmle_properties as two_node_properties
    from tests.studies import learned_rule_cvtmle_boundary as boundary
    from tests.studies import learned_rule_optimal_value as optimal
    from tests.studies import learned_rule_optimal_value_properties as optimal_properties

    others = base.declared_sample_seeds(
        two_node.STUDY,
        two_node.PRIMARY_REPLICATES,
        two_node_properties.PROPERTY_DRAWS,
        two_node_properties.suffixes(two_node.STUDY),
    )
    others |= base.declared_sample_seeds(boundary.STUDY, boundary.PRIMARY_REPLICATES, (), {})
    for module, module_properties in [*_x11_modules(), (optimal, optimal_properties)]:
        others |= base.declared_sample_seeds(
            module.STUDY,
            module.PRIMARY_REPLICATES,
            module_properties.PROPERTY_DRAWS,
            module_properties.suffixes(module.STUDY),
        )
    return others


def _own_sample_seeds() -> set[int]:
    return base.declared_sample_seeds(
        study.STUDY,
        study.PRIMARY_REPLICATES,
        properties.PROPERTY_DRAWS,
        properties.suffixes(study.STUDY),
    )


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


def test_the_sample_seeds_are_distinct() -> None:
    total = study.PRIMARY_REPLICATES + sum(draw.replicates for draw in properties.PROPERTY_DRAWS)
    assert len(_own_sample_seeds()) == total


def test_no_sample_seed_is_another_x11_studys() -> None:
    own = _own_sample_seeds()
    assert own <= learned_rule_run.declared_sample_seeds()
    assert own & _other_x11_seeds() == set()


#: The candidates refused before 20272021 for drawing declared sample seeds of another X11 study,
#: each with the number it would draw at the declared counts. A later X11 study can only add to
#: them.
REFUSED_CANDIDATES = {
    20272001: 1,
    20272003: 3,
    20272005: 3,
    20272009: 1,
    20272011: 1,
    20272013: 1,
    20272015: 2,
    20272017: 4,
    20272019: 1,
}
#: The candidate refused for drawing a sample seed of another study's pilot: 20272007 draws one
#: of ``learned-rule-optimal-value``'s pilot label 20269193.
PILOT_REFUSED = {20272007: 20269193}


def _candidate_seeds(seed: int) -> set[int]:
    record = dataclasses.replace(study.STUDY, seed=seed, resampling_seed=seed + 1)
    return base.declared_sample_seeds(
        record,
        study.PRIMARY_REPLICATES,
        properties.PROPERTY_DRAWS,
        properties.suffixes(record),
    )


def test_the_first_seed_candidates_were_refused() -> None:
    from tests.unit import test_learned_rule_optimal_value_design as optimal

    others = _other_x11_seeds()
    for seed, clashes in REFUSED_CANDIDATES.items():
        assert len(_candidate_seeds(seed) & others) >= clashes, seed
    for seed, label in PILOT_REFUSED.items():
        drawn = {
            int(np.random.SeedSequence([label, k, i]).generate_state(2)[0])
            for k, draws in optimal.PILOT_LABELS[label]
            for i in range(draws)
        }
        assert _candidate_seeds(seed) & drawn, seed
    candidates = [*REFUSED_CANDIDATES, *PILOT_REFUSED]
    assert sorted(candidates) == list(range(20272001, study.SEED, 2))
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
        assert not _pilot_seeds(label, draws) & declared, label


# ---------------------------------------------------------------------------- the sizing

#: The pilot's readings (``rows/X11/scripts/b2-adaptive-pilot/readings.py`` on the 4,000 rows of
#: ``pilot.jsonl``; no failed fit, no solver warning, rule L4 on every row), pooling the three
#: labels. The bias is in SDs; the positive's coverage reads the reported range-logit interval,
#: each control's the symmetric Wald interval, as the study builds them.
PILOT = ({"ratio": 0.975323, "bias": 0.011418, "coverage": 0.94425}, 4_000)
PILOT_CONTROLS = {"shrunken": (0.780259, 0.868), "noise": (0.719211, 0.83525)}
#: The mean seconds per fit, harness included (4 processes on 4 cores, so CPU-seconds per fit).
PILOT_SECONDS = 5.29


def _design() -> Any:
    from tests.unit import test_learned_regimen_ltmle_design as rules

    return rules


def test_the_primary_count() -> None:
    rules = _design()
    reading, pilot = PILOT

    def passes(replicates: int) -> float:
        return rules.bias_pass(reading["bias"], replicates, pilot) * rules.floor_pass(
            reading["coverage"], replicates, study.STUDY.margins.coverage_floor, pilot
        )

    assert study.PRIMARY_REPLICATES == rules._smallest(passes) == 1_200
    assert passes(1_200) > 0.998


def test_the_calibration_count() -> None:
    """The predictive per-cell rule on the 4,000 pooled draws gives 8,400 (0.951); with the
    readings as known it passes at 0.998. On the first 2,000 draws no count reached 0.95, so the
    pilot was extended."""
    rules = _design()
    reading, pilot = PILOT
    count = properties.CALIBRATION_REPLICATES
    assert count == rules._smallest(lambda r: rules.calibration_pass(r, reading, pilot)) == 8_400
    assert rules.calibration_pass(count, reading, pilot) == pytest.approx(0.951, abs=1e-3)
    assert rules.calibration_pass(count, reading, None) > 0.998


def test_the_controls_fail_at_the_declared_count() -> None:
    rules = _design()
    _, pilot = PILOT
    for ratio, coverage in PILOT_CONTROLS.values():
        assert rules.control_pass(ratio, properties.CALIBRATION_REPLICATES, pilot) > 0.999
        assert ratio < study.STUDY.margins.calibration_se_ratio[0]
        assert coverage < study.STUDY.margins.calibration_coverage[0]


def test_the_family_pass() -> None:
    rules = _design()
    reading, pilot = PILOT
    primary = rules.bias_pass(reading["bias"], study.PRIMARY_REPLICATES, pilot) * rules.floor_pass(
        reading["coverage"], study.PRIMARY_REPLICATES, study.STUDY.margins.coverage_floor, pilot
    )
    family = primary * rules.calibration_pass(properties.CALIBRATION_REPLICATES, reading, pilot)
    assert family == pytest.approx(0.95, abs=0.005)


def test_the_budget() -> None:
    """9,600 fits, about 14 CPU-hours at the pilot's rate."""
    fits = study.PRIMARY_REPLICATES + properties.CALIBRATION_REPLICATES
    assert fits == 9_600
    assert fits * PILOT_SECONDS / 3600 == pytest.approx(14.1, abs=0.1)


# ------------------------------------------------------------------- the harness with sieves


@pytest.fixture(scope="module")
def adaptive_fold() -> tuple[pd.DataFrame, Any, np.ndarray]:
    """One adaptive fit, and the training rows of its first fold."""
    frame = law.draw(law.DECLARED_N, 20271999)
    result = law.fit(frame, study.LEARNER, 5)
    rows = np.zeros(len(frame), dtype=bool)
    train, _ = next(iter(result.folds))
    rows[np.asarray(train)] = True
    return frame, result, rows


def test_a_finer_scan_finds_the_same_breakpoints_and_value(
    adaptive_fold: tuple[pd.DataFrame, Any, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sieve rules switch 20 to 30 times per ``W2`` level; a scan ten times finer must find
    no breakpoint the declared scan missed."""
    frame, _, rows = adaptive_fold
    rules = law.fitted_rules(law.q_learning(frame, rows, study.LEARNER).models, "fold 0")
    coarse = {w2: law.breakpoints(rules, w2) for w2 in law.W2_LEVELS}
    value = law.rule_value(rules).value
    monkeypatch.setattr(law, "SCAN", np.linspace(-1.0, 1.0, 40_001))
    for w2 in law.W2_LEVELS:
        fine = law.breakpoints(rules, w2)
        assert len(fine) == len(coarse[w2]) and np.allclose(fine, coarse[w2], atol=1e-12), w2
    assert len(coarse[0.0]) + len(coarse[1.0]) > 10
    assert law.rule_value(rules).value == pytest.approx(value, abs=1e-12)


def test_rule_l4_catches_a_sieve_with_another_knot_rule(
    adaptive_fold: tuple[pd.DataFrame, Any, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deliberate mutation: the longhand refits with ``rate=0.25``, so its knots differ from
    the fit's, and the harness must refuse the fit."""
    frame, result, _ = adaptive_fold
    assert law.harness(result, frame, study.LEARNER).rows_checked == len(frame)
    monkeypatch.setitem(law.PSEUDO_LEARNERS, study.LEARNER, lambda: law.SieveRegression(rate=0.25))
    with pytest.raises(law.HarnessMismatch):
        law.harness(result, frame, study.LEARNER)
