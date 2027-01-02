"""The ``ovb_limit`` rows that the gated cells of ``learned-rule-ovb-limits`` license (X11 (n2)).

Each row must name cells that passed in the committed ``properties.csv`` and cover the
configuration that a declared fit of each named cell records. Its event floor must lie
between the minimum and the 5th percentile of the smallest arm event count over the named
cells' property draws. The mutation controls show that a smaller fit, an in-sample adaptive
learner or another fold count stays descriptive, and that an experimental estimate under any of the rows
prints unlicensed (plan W17 (d)). The reporting cells S8 to S10 add no row, and their fits'
limits print unlicensed.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly.sensitivity.omitted_variable as ov
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    FitConfiguration,
    LimitCauses,
    VerdictEvidence,
    event_count,
    fit_configuration,
    read_limits,
)
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies import learned_rule_ovb_limits as study
from tests.studies import learned_rule_ovb_limits_properties as properties

pytestmark = pytest.mark.xdist_group("learned_rule_ovb_limits_registry")

#: A fixed draw and fold seed for each configuration fit, outside the declared streams.
CONFIGURATION_SEEDS = (123_457, 98_765)

#: The bias multiplier of the calibration cells, |rho| sqrt(cf_y cf_d / (1 - cf_d)) at cf_y 0.3,
#: cf_d 0.2 and rho 1, computed here apart from the registry's own constant.
CALIBRATION_STRENGTH = float(np.sqrt(0.3 * 0.2 / 0.8))

#: The one-sided level at which the cells read each limit.
LEVEL = law.LIMIT_LEVEL


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if study.STUDY.slug in row.study_ids]


def _cited(row: VerdictEvidence) -> tuple[str, ...]:
    """The cells of ``learned-rule-ovb-limits`` that the row cites."""
    (cells,) = [record.cells for record in row.studies if record.study == study.STUDY.slug]
    return cells


def _cells(row: VerdictEvidence) -> list[tuple[str, str]]:
    """Each ``(scenario, parameter label)`` a row names, in order and without repeats."""
    named: list[tuple[str, str]] = []
    for cell in _cited(row):
        family, rest = cell.split("/", 1)
        assert family == "interval_calibration"
        scenario, label = rest.split("__", 1)[0].rsplit("_", 1)[0].split("_", 1)
        if (scenario, label) not in named:
            named.append((scenario, label))
    return named


@cache
def _fitted(scenario: str) -> Any:
    sample, fold = CONFIGURATION_SEEDS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return law.fit(scenario, law.draw(scenario, law.N, sample), fold)


def _result(scenario: str, label: str) -> tuple[Any, str]:
    parameter = law.parameter(scenario, label)
    return law.result_of(_fitted(scenario), scenario, parameter), parameter.name


def _supported_result(scenario: str, label: str) -> tuple[Any, str]:
    """The declared fit with its estimate relabeled ``supported``.

    No estimate of a learned or an optimal rule reads ``supported``, so the label alone would
    make every limit descriptive. The relabeled fit shows what the strength alone decides.
    """
    result, name = _result(scenario, label)
    assert result[name].support.label == "experimental"
    estimate = replace(
        result[name], support=replace(result[name].support, label="supported", reason="")
    )
    return replace(result, estimates={**result.estimates, name: estimate}), name


@cache
def _configuration(scenario: str, label: str) -> FitConfiguration:
    """The declared fit's configuration, read at the calibration cells' strength."""
    result, name = _result(scenario, label)
    return replace(fit_configuration(result, name), strength=CALIBRATION_STRENGTH, level=LEVEL)


def _covered(row: VerdictEvidence) -> FitConfiguration:
    """The configuration of the row's first cell, at the row's event floor."""
    scenario, label = _cells(row)[0]
    configuration = _configuration(scenario, label)
    if row.scope.min_event_count_min is None:
        return configuration
    return replace(configuration, min_event_count=row.scope.min_event_count_min)


def _event_count(frame: pd.DataFrame) -> int:
    """The smallest count of events or non-events in either arm of a binary-outcome frame.

    This mirrors ``cleverly.validation._interpretation.event_count`` on the fully observed
    frames of these laws; :func:`test_the_event_count_reads_the_fit` checks it on one fit.
    """
    counts = []
    for arm in (0.0, 1.0):
        outcome = frame.loc[frame["A"] == arm, "Y"].to_numpy(dtype=float)
        events = int(np.count_nonzero(outcome > 0.5))
        counts.extend((events, outcome.size - events))
    return min(counts)


@cache
def _property_event_counts(scenario: str) -> np.ndarray:
    """The event count of each ``interval_calibration`` property draw of ``scenario``."""
    counts = []
    for key in properties._payloads(study.STUDY, None):
        family, label, _, n, _, sample_seed, _, _ = key[0]
        if family == "interval_calibration" and label == scenario:
            counts.append(_event_count(law.draw(scenario, n, sample_seed)))
    assert len(counts) == properties.PROPERTY_REPLICATES
    return np.asarray(counts)


def test_one_row_per_rule_of_a_gated_cell() -> None:
    rules = {
        "+".join(features) for scenario in law.GATED for features in law.FEATURES[scenario].values()
    }
    found = [row.rule for row in _rows()]
    assert sorted(found) == sorted(rules)
    assert all(row.instrument == "ovb_limit" for row in _rows())
    assert all(row.rung == "L2" and not row.exact for row in _rows())


def test_every_gated_cell_is_named_and_no_reporting_cell() -> None:
    named = {cell for row in _rows() for cell in _cells(row)}
    declared = {
        (scenario, parameter.label)
        for scenario in law.GATED
        for parameter in law.PARAMETERS[scenario]
    }
    assert named == declared
    assert not {scenario for scenario, _ in named} & set(law.REPORTING)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_each_row_names_passing_cells(row: VerdictEvidence) -> None:
    table = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    passed = {
        f"{record.property}/{record.cell}": bool(record.property_passed)
        for record in table.itertuples()
    }
    assert _cited(row)
    for cell in _cited(row):
        assert passed[cell], cell


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_each_rule_is_what_its_cells_read(row: VerdictEvidence) -> None:
    for scenario, label in _cells(row):
        assert "+".join(law.FEATURES[scenario][label]) == row.rule, (scenario, label)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_each_row_covers_a_declared_fit_of_every_cell_it_names(row: VerdictEvidence) -> None:
    for scenario, label in _cells(row):
        configuration = _configuration(scenario, label)
        if row.scope.min_event_count_min is not None:
            # The floor is read against every property draw below; one draw does not decide it.
            configuration = replace(configuration, min_event_count=row.scope.min_event_count_min)
        assert row.scope.mismatch(configuration) is None, (scenario, label)
        # The axes the event floor does not replace are read off the fit itself.
        assert configuration.rule_learner == "plug_in" and not configuration.weighted
        assert configuration.targeting == "pooled"


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_only_the_estimates_label_withholds_the_license_of_the_declared_fit(
    row: VerdictEvidence,
) -> None:
    for scenario, label in _cells(row):
        result, name = _result(scenario, label)
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0, level=LEVEL)
        if bounds.limit_refusal is not None:
            continue
        reading = bounds.limit_reading
        assert reading is not None, (scenario, label)
        # The row covers the fit, and the estimate's own label withholds the license.
        assert result[name].support.label == "experimental"
        assert not reading.licensed and reading.causes is not None
        assert reading.causes.estimate and not reading.causes.configuration
        assert reading.causes.width is None


def test_every_binary_outcome_row_has_an_event_floor() -> None:
    # A row whose floor were dropped would leave the floor test below without it silently.
    binary = [row for row in _rows() if row.scope.outcome_families == {"binomial"}]
    assert len(binary) == 6
    assert all(row.scope.min_event_count_min is not None for row in binary)
    others = [row for row in _rows() if row not in binary]
    assert all(row.scope.outcome_families == {"gaussian"} for row in others)


@pytest.mark.parametrize(
    "row",
    [row for row in _rows() if row.scope.outcome_families == {"binomial"}],
    ids=lambda row: row.rule,
)
def test_each_event_floor_lies_inside_the_property_draws(row: VerdictEvidence) -> None:
    floor = row.scope.min_event_count_min
    assert floor is not None
    for scenario in {scenario for scenario, _ in _cells(row)}:
        counts = _property_event_counts(scenario)
        assert counts.min() <= floor <= np.percentile(counts, 5), (scenario, floor)


def test_a_floor_above_the_fifth_percentile_fails() -> None:
    # Deliberate-mutation control: a floor of 400 lies above S1's 5th percentile.
    assert np.percentile(_property_event_counts("S1"), 5) < 400


def test_the_event_count_reads_the_fit() -> None:
    # The mirror above must agree with the package's own count on a declared fit.
    sample, _ = CONFIGURATION_SEEDS
    result, name = _result("S1", "value")
    assert _event_count(law.draw("S1", law.N, sample)) == event_count(result.data)
    assert _configuration("S1", "value").min_event_count == event_count(result.data)
    assert name == law.parameter("S1", "value").name


#: One widening of each keyed axis, and the mismatch the row must name for it.
_WIDENINGS: tuple[tuple[str, Any, str], ...] = (
    ("n", 1_500, "n = 1500 (below 2000)"),
    ("in_sample_adaptive", True, "in-sample learner outside the Donsker classes"),
    ("cross_fitting", "folds=3", "cross-fitting 'folds=3'"),
    ("estimand_kind", "arm:ate", "estimand kind 'arm:ate'"),
    ("arms", 3, "arm count 3"),
    ("known_mechanism", None, "known mechanism"),
    ("covariates_per_row", 0.01, "covariates per row 0.01"),
    ("fitted_columns", 10.0, "squared fitted columns per row 0.05"),
    ("fitted_columns", float("inf"), "squared fitted columns per row inf"),
    ("rule_learner", "blip:LinearRegression()", "rule learner 'blip:LinearRegression()'"),
    ("weighted", True, "weighted True"),
    ("targeting", "fold", "targeting scheme 'fold'"),
    ("strength", 0.9, "strength 0.9"),
    ("strength", CALIBRATION_STRENGTH * 1.01, "strength "),
    ("strength", None, "strength None (no single strength)"),
)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
@pytest.mark.parametrize(
    ("axis", "value", "named"), _WIDENINGS, ids=[f"{axis}={value}" for axis, value, _ in _WIDENINGS]
)
def test_a_fit_outside_any_keyed_axis_stays_descriptive(
    row: VerdictEvidence, axis: str, value: Any, named: str
) -> None:
    # Deliberate-mutation controls: the row reaches no fit that no cell ran. Each widening
    # of an axis in _lr_rows (a set that admits the value, or None) fails here.
    configuration = _covered(row)
    assert row.scope.mismatch(configuration) is None
    if axis == "known_mechanism":
        value = not configuration.known_mechanism
    found = row.scope.mismatch(replace(configuration, **{axis: value}))
    assert found is not None and found.startswith(named), (axis, found)


@pytest.mark.parametrize(
    "row",
    [row for row in _rows() if row.scope.outcome_families == {"binomial"}],
    ids=lambda row: row.rule,
)
def test_a_fit_below_the_event_floor_stays_descriptive(row: VerdictEvidence) -> None:
    floor = row.scope.min_event_count_min
    assert floor is not None
    below = replace(_covered(row), min_event_count=floor - 1)
    assert row.scope.mismatch(below) == f"minimum event count {floor - 1}"


def test_a_weaker_confounder_is_covered() -> None:
    # The strength axis is an upper bound: zero strength is the estimate's own interval.
    row = next(row for row in _rows() if row.rule == "learned_rule")
    for strength in (0.0, CALIBRATION_STRENGTH / 2, CALIBRATION_STRENGTH * 0.99):
        assert row.scope.mismatch(replace(_covered(row), strength=strength)) is None


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_each_strength_cap_is_the_calibration_strength(row: VerdictEvidence) -> None:
    # A cap moved even 1% off the cells' multiplier fails here.
    assert row.scope.strength_max == pytest.approx(CALIBRATION_STRENGTH, rel=1e-12)


def test_the_optimal_row_covers_a_known_mechanism_only() -> None:
    row = next(row for row in _rows() if row.rule == "learned_rule+optimal_rule")
    assert row.scope.known_mechanism == {True}
    # S9 is the same law and fit with an estimated mechanism, independent of the cap.
    assert row.scope.mismatch(_configuration("S9", "optimal")) == "known mechanism False"


def test_the_rows_pin_the_rule_learner_and_no_nuisance_learner() -> None:
    """A row keeps the rule learner, which picks the rule the estimand values, and names no
    nuisance learner (X129 PR 4). It asks for a column count of the models whose error its limits
    carry, and covers any learner for the others (X341)."""
    for row in _rows():
        assert row.scope.rule_learners == {"plug_in"}
        assert row.scope.weighted == {False}
        assert row.scope.targeting_schemes == {"pooled"}
        assert not row.scope.in_sample_adaptive
        covered = _covered(row)
        other = replace(
            covered,
            learners=("RandomForestRegressor()", "RandomForestClassifier()"),
            intermediate_learner="RandomForestClassifier()",
        )
        assert row.scope.mismatch(other) is None, row.rule
        counted = {
            "learned_rule+optimal_rule": {"outcome"},
            "intermediate+learned_rule": {"treatment", "intermediate"},
        }.get(row.rule, {"treatment"})
        assert row.scope.counted_models == counted, row.rule
        for model in ("outcome", "treatment", "response", "intermediate"):
            flexible = replace(other, uncounted_models=frozenset({model}))
            expected = [f"no column count for the {model} model"] if model in counted else []
            assert row.scope.mismatches(flexible) == expected, (row.rule, model)


@cache
def _variant(change: str) -> tuple[Any, str]:
    """A fresh S1 or S5 fit that changes one setting no cell ran, and its parameter name."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LinearRegression

    from cleverly.estimators import TMLE
    from cleverly.interventions import LearnedRule
    from tests.studies import _learned_rule_intermediate_law as intermediate

    sample, fold = CONFIGURATION_SEEDS
    name = law.parameter("S1", "value").name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if change == "intermediate_learner":
            frame = law.draw("S5", law.N, sample)
            estimator = intermediate.estimator(intermediate.declared_learner(), fold)
            estimator.intermediate_learner = RandomForestClassifier(
                n_estimators=20, min_samples_leaf=50, random_state=0
            )
            fitted = estimator.fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=list(intermediate.COVARIATES),
                intermediate="Z",
            )
            parameter = law.parameter("S5", "z1")
            return law.result_of(fitted, "S5", parameter), parameter.name
        frame = law.draw("S1", law.N, sample)
        settings: dict[str, Any] = {}
        weights = None
        if change == "rule_learner":
            settings["learned_rule"] = LearnedRule(loss="blip", learner=LinearRegression())
        if change == "targeting":
            settings["targeting_scheme"] = "fold"
        if change == "weighted":
            frame = frame.assign(w=np.random.default_rng(0).uniform(0.5, 1.5, len(frame)))
            weights = "w"
        estimator = TMLE(
            **{
                "learned_rule": LearnedRule(),
                "n_folds": law.base.N_FOLDS,
                "targeting_scheme": "pooled",
                "g_bounds": "auto",
                "outcome_learner": law.base.outcome_learner(),
                "treatment_learner": law.base.treatment_learner(),
                "random_state": fold,
                "cv_evaluation": True,
                **settings,
            }
        )
        fitted = estimator.fit(
            frame, outcome="Y", treatment="A", covariates=list(law.base.COVARIATES), weights=weights
        )
        return fitted.single(), name


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ("rule_learner", "rule learner 'blip:"),
        ("targeting", "targeting scheme 'fold'"),
        ("weighted", "weighted True"),
    ],
)
def test_a_fresh_fit_that_no_cell_ran_prints_descriptive_limits(change: str, named: str) -> None:
    """The review's probes: each setting reads off the fit and unlicenses its limits."""
    result, name = _variant(change)
    bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0, level=LEVEL)
    assert bounds.limit_reading is not None and not bounds.limit_reading.licensed
    features = "+".join(bounds.features)
    row = next(row for row in _rows() if row.rule == features)
    found = row.scope.mismatches(
        replace(fit_configuration(result, name), strength=0.1, level=LEVEL)
    )
    assert any(item.startswith(named) for item in found), found


def test_a_fresh_fit_with_a_forest_intermediate_is_descriptive() -> None:
    """The representer holds the intermediate's model, and a forest has no column count (X341)."""
    result, name = _variant("intermediate_learner")
    bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0, level=LEVEL)
    features = "+".join(bounds.features)
    row = next(row for row in _rows() if row.rule == features)
    configuration = replace(fit_configuration(result, name), strength=0.1, level=LEVEL)
    assert not configuration.in_sample_adaptive
    assert row.scope.mismatches(configuration) == ["no column count for the intermediate model"]
    assert bounds.limit_reading is not None
    assert bounds.limit_reading.causes == LimitCauses(
        estimate=True, crowding="flexible_intermediate"
    )
    # Mutation control: a row that names the treatment model alone covers the fit.
    fewer = replace(row.scope, counted_models=frozenset({"treatment"}))
    assert fewer.covers(configuration)


@pytest.mark.parametrize(("cf_d", "licensed"), [(0.195, True), (0.205, False)])
def test_a_fit_just_inside_or_outside_the_cap(cf_d: float, licensed: bool) -> None:
    # cf_y 0.3 with cf_d 0.195 puts the multiplier at 0.270, just below the cap 0.274, and
    # cf_d 0.205 at 0.278, just above it.
    multiplier = float(np.sqrt(0.3 * cf_d / (1.0 - cf_d)))
    assert (multiplier < CALIBRATION_STRENGTH) == licensed
    assert abs(multiplier / CALIBRATION_STRENGTH - 1.0) < 0.02
    result, name = _supported_result("S7", "optimal")
    bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=cf_d, rho=1.0, level=LEVEL)
    assert bounds.limit_reading is not None and bounds.limit_reading.licensed == licensed


def _rva_multiplier(rva: float) -> float:
    """The multiplier of the equal strength cf_y = cf_d = rva at rho 1, computed apart."""
    return float(np.sqrt(rva * rva / (1.0 - rva)))


def test_the_bound_reads_its_robustness_value_at_its_own_strength() -> None:
    """N1: the bound's printed RVa and robustness_value() agree on one licence.

    At the default strengths (multiplier 0.03) the limits are licensed. Their robustness value
    against 0 lies near 0.555, whose multiplier lies far above the cap, so it prints
    descriptive in the summary and in ``to_dict()``, as ``robustness_value()`` reads it.
    """
    result, name = _supported_result("S7", "optimal")
    bounds = ov.omitted_variable_bounds(result, name, level=LEVEL)
    assert bounds.limit_reading is not None and bounds.limit_reading.licensed
    rva = bounds.robustness_value_ci
    assert rva is not None and _rva_multiplier(rva) > CALIBRATION_STRENGTH
    assert bounds.rva_reading is not None and not bounds.rva_reading.licensed
    assert bounds.rva_descriptive and not bounds.limit_descriptive
    row = bounds.to_dict()
    assert row["limit_licensed"] is True and row["rva_limit_licensed"] is False
    text = str(bounds.summary())
    assert "licenses the robustness value of the 97.5% limit" in " ".join(text.split())
    value = ov.robustness_value(result, name, level=LEVEL)
    assert value["rva"] == pytest.approx(rva, rel=1e-12)
    assert value["limit_licensed"] is False
    assert value["limit_sentence"] == bounds.rva_reading.sentence


def _null_at_rva(result: Any, name: str, target: float) -> tuple[float, float]:
    """A null whose confidence-limit robustness value lies within 0.005 of ``target``."""
    psi = float(result[name].psi)
    low, high = 0.0, psi
    for _ in range(40):
        null = (low + high) / 2.0
        rva = float(ov.robustness_value(result, name, null_hypothesis=null, level=LEVEL)["rva"])
        if abs(rva - target) < 0.005:
            return null, rva
        low, high = (null, high) if rva > target else (low, null)
    raise AssertionError(f"no null gives an rva near {target}")


@pytest.mark.parametrize(
    ("target", "licensed"),
    [
        # Multiplier 0.051, below the cap.
        (0.05, True),
        # rva 0.25 lies below the cap, but its multiplier 0.289 lies above: dropping the
        # inversion would license it.
        (0.25, False),
        # Multiplier 0.71, far above the cap: forcing the strength to 0 would license it.
        (0.5, False),
    ],
)
def test_the_robustness_value_licence_reads_its_strength(target: float, licensed: bool) -> None:
    """N2: robustness_value() licenses its limit only at the multiplier its RVa implies."""
    result, name = _supported_result("S7", "optimal")
    null, rva = _null_at_rva(result, name, target)
    assert (_rva_multiplier(rva) <= CALIBRATION_STRENGTH) == licensed
    value = ov.robustness_value(result, name, null_hypothesis=null, level=LEVEL)
    assert value["limit_licensed"] is licensed
    bounds = ov.omitted_variable_bounds(result, name, null_hypothesis=null, level=LEVEL)
    assert bounds.rva_reading is not None and bounds.rva_reading.licensed is licensed


def test_a_stronger_confounder_prints_descriptive_limits() -> None:
    result, name = _supported_result("S7", "optimal")
    licensed = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0, level=LEVEL)
    assert licensed.limit_reading is not None and licensed.limit_reading.licensed
    weaker = ov.omitted_variable_bounds(result, name, cf_y=0.1, cf_d=0.1, rho=1.0, level=LEVEL)
    assert weaker.limit_reading is not None and weaker.limit_reading.licensed
    stronger = ov.omitted_variable_bounds(result, name, cf_y=0.9, cf_d=0.9, rho=1.0, level=LEVEL)
    assert stronger.limit_reading is not None and not stronger.limit_reading.licensed


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_an_experimental_estimate_under_any_row_prints_unlicensed(row: VerdictEvidence) -> None:
    """W17 (d): the cap withdraws every row's licence from an experimental estimate."""
    assert read_limits("ovb_limit", row.rule, _covered(row), LEVEL).licensed
    capped = read_limits("ovb_limit", row.rule, _covered(row), LEVEL, supported=False)
    assert not capped.licensed
    assert capped.causes == interpretation.LimitCauses(estimate=True)
    assert "the study does not cover the estimate that these limits adjust" in capped.sentence


#: The axis on which each reporting cell lies outside the row its features name.
_REPORTING_MISMATCH = {"S8": "arm count 3", "S9": "known mechanism False", "S10": "cross-fitting"}


@pytest.mark.parametrize("scenario", law.REPORTING)
def test_a_reporting_cell_prints_unlicensed_limits(scenario: str) -> None:
    for parameter in law.PARAMETERS[scenario]:
        result, name = _result(scenario, parameter.label)
        assert result[name].support.label == "experimental"
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0, level=LEVEL)
        assert bounds.limit_reading is not None and not bounds.limit_reading.licensed
        assert bounds.limit_descriptive
        # Independent of the estimate cap: the row the features name does not cover the fit.
        features = "+".join(bounds.features)
        row = next(row for row in _rows() if row.rule == features)
        found = row.scope.mismatch(_configuration(scenario, parameter.label))
        assert found is not None and found.startswith(_REPORTING_MISMATCH[scenario]), found
