"""The ``ovb_limit`` row of a plug-in bound with no feature (X326).

``omitted-variable-bound-plugin-se`` read each end of the bound plus and minus 1.96 standard
errors, so the row covers the one-sided 97.5% limit alone. These tests recompute its coverage one
side at a time from the committed replicates, and check that a fresh fit of each cited scenario
reads the row. One step past each axis leaves the fit descriptive, and so does the other
estimator of ``nu**2``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from cleverly.sensitivity.omitted_variable import (
    omitted_variable_bounds,
    robustness_value,
    sensitivity_elements,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import VERDICT_EVIDENCE, FitConfiguration, resolve
from tests.studies import omitted_variable_bound_plugin as study
from tests.studies.evidence.manifest import read_rows

pytestmark = pytest.mark.xdist_group("ovb_limit_plugin_registry")

FAMILY = "interval_calibration"
SCENARIOS = ("binary_logistic_crossfit", "binary_logistic_ridge_crossfit")
ESTIMANDS = ("ate", "att", "atc")
LEVEL = 0.975
(ROW,) = [
    row
    for row in VERDICT_EVIDENCE
    if (row.instrument, row.rule) == ("ovb_limit", interpretation.PLUGIN_BOUND)
]


@cache
def _fit(scenario: str) -> Any:
    frame, _ = study.draw_from_seed(scenario, 1000, 5)
    return study.fit(frame, scenario)


def _bound(scenario: str, estimand: str, **changes: Any) -> Any:
    settings = {"cf_y": 0.5, "cf_d": 0.5, "level": LEVEL, "nu2_estimator": "plugin", **changes}
    return omitted_variable_bounds(_fit(scenario), estimand, **settings)


def _configuration(scenario: str, estimand: str) -> FitConfiguration:
    configuration = interpretation.fit_configuration(_fit(scenario), estimand)
    return replace(configuration, strength=ROW.scope.strength_max, level=LEVEL)


def test_the_row_cites_every_passing_cell_of_its_scenarios() -> None:
    (record,) = ROW.studies
    assert record.study == study.STUDY.slug
    table = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    table = table.set_index(table["property"] + "/" + table["cell"])
    cells = table.loc[list(record.cells)]
    assert cells[["passed", "property_passed"]].all(axis=None)
    assert set(cells["role"]) == {"positive"} and set(cells["n"]) == {1000}
    due = {
        f"{FAMILY}/{scenario}_{estimand}_{end}__correctly_specified"
        for scenario in SCENARIOS
        for estimand in ESTIMANDS
        for end in ("lower", "upper")
    }
    assert set(record.cells) == due


def test_the_sentence_gives_the_lowest_one_sided_coverage() -> None:
    columns = ["property", "cell", "estimate", "std_error", "truth"]
    rows = read_rows(study.STUDY.artifacts / "property-replicates.parquet", columns=columns)
    rows = rows.loc[(rows["property"] + "/" + rows["cell"]).isin(ROW.cells)]
    assert rows["cell"].nunique() == len(ROW.cells)
    z = float(norm.ppf(LEVEL))
    lower_end = rows["cell"].str.contains("_lower__")
    limit = rows["estimate"] + z * rows["std_error"].where(~lower_end, -rows["std_error"])
    covered = (limit <= rows["truth"]).where(lower_end, limit >= rows["truth"])
    lowest = covered.groupby(rows["cell"]).mean().min()
    assert lowest == pytest.approx(interpretation._PLUGIN_LOWEST, abs=0.00051)
    assert f"at least {100 * interpretation._PLUGIN_LOWEST:.1f}% of the time" in ROW.sentence


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_a_fresh_study_fit_reads_the_row(scenario: str) -> None:
    for estimand in ESTIMANDS:
        bound = _bound(scenario, estimand)
        assert bound.features == () and bound.limit_reading.licensed
        assert bound.limit_reading.sentence == ROW.sentence


def test_the_reported_limit_is_no_narrower_than_the_one_the_study_read() -> None:
    """The study read the end -/+ 1.96 unscaled errors; the report reads the estimate's rule."""
    z = float(norm.ppf(LEVEL))
    for scenario in SCENARIOS:
        for estimand in ESTIMANDS:
            result, bound = _fit(scenario), _bound(scenario, estimand)
            elements = sensitivity_elements(result, estimand, nu2_estimator="plugin")
            own = np.asarray(result[estimand].influence_curve)
            for side, end, limit in (
                (-1.0, bound.lower, bound.ci_lower),
                (1.0, bound.upper, bound.ci_upper),
            ):
                curve = own + side * bound.confounding_strength * np.asarray(elements.psi_max_bias)
                read = z * np.sqrt(np.sum(curve**2)) / len(curve)
                # The two rules differ: about 4% at n = 1,000.
                assert 1.0 < side * (limit - end) / read < 1.6
    assert "the study did not measure its coverage" in ROW.sentence


def test_the_row_equals_its_cells_on_every_axis() -> None:
    configurations = [_configuration(name, token) for name in SCENARIOS for token in ESTIMANDS]
    scope = ROW.scope
    axes = {
        "methods": "method",
        "estimand_kinds": "estimand_kind",
        "outcome_families": "outcome_family",
        "treatment_kinds": "treatment_kind",
        "cross_fitting": "cross_fitting",
        "inference": "inference",
        "known_mechanism": "known_mechanism",
        "arms": "arms",
        "nodes": "nodes",
        "procedures": "procedure",
        "targets": "target",
        "weighted": "weighted",
        "targeting_schemes": "targeting",
    }
    for field, axis in axes.items():
        assert getattr(scope, field) == {getattr(item, axis) for item in configurations}, field
    assert scope.n_min == 1000 and {item.n for item in configurations} == {1000}
    per_row = {item.covariates_per_row for item in configurations}
    assert per_row == {scope.covariates_per_row_max}
    squared = pytest.approx(max(per_row) ** 2 * 1000)
    assert scope.covariates_squared_per_row_max == squared
    assert scope.columns_squared_per_row_max == squared
    assert {item.fitted_columns for item in configurations} == {4.0}


@pytest.mark.parametrize(
    "change",
    [
        {"outcome_family": "binomial"},
        {"estimand_kind": "ey1"},
        {"cross_fitting": "folds=10"},
        {"cross_fitting": "off"},
        {"known_mechanism": True},
        {"arms": 3},
        {"weighted": True},
        {"clusters": 200},
        {"coarsened": True},
        {"n": 999},
        {"covariates_per_row": 0.005},
        {"fitted_columns": 5.0},
        {"uncounted_models": frozenset({"treatment"})},
        {"strength": 0.72},
        {"level": 0.95},
    ],
    ids=lambda change: "-".join(f"{key}={value}" for key, value in change.items()),
)
def test_one_step_past_an_axis_is_descriptive(change: Mapping[str, Any]) -> None:
    configuration = _configuration(SCENARIOS[0], "ate")
    assert resolve("ovb_limit", interpretation.PLUGIN_BOUND, configuration).licensed
    outside = replace(configuration, **change)
    assert not resolve("ovb_limit", interpretation.PLUGIN_BOUND, outside).licensed


def test_the_squared_covariates_bind_where_the_ratio_does_not() -> None:
    """The bias in standard errors is of order p / sqrt(n), so p / n alone lets it grow."""
    configuration = _configuration(SCENARIOS[0], "ate")
    large = replace(configuration, n=20_000, covariates_per_row=60 / 20_000)
    assert ROW.scope.mismatch(large) == "squared covariates per row 0.18"
    # Mutation control: without the cap, 60 covariates at n = 20,000 read the row.
    loose = replace(ROW.scope, covariates_squared_per_row_max=None)
    assert loose.covers(large)


def test_each_estimator_of_nu2_reads_its_own_rows() -> None:
    robust = _bound(SCENARIOS[0], "ate", nu2_estimator="doubly_robust")
    assert robust.limit_descriptive
    value = robustness_value(_fit(SCENARIOS[0]), "ate", level=LEVEL, nu2_estimator="doubly_robust")
    assert value["limit_licensed"] is False
    # Both functions ask for the rule of the estimator they ran.
    for estimator in ("plugin", "doubly_robust"):
        own = robustness_value(_fit(SCENARIOS[0]), "ate", level=LEVEL, nu2_estimator=estimator)
        bound = _bound(SCENARIOS[0], "ate", nu2_estimator=estimator)
        assert own["limit_sentence"] == bound.rva_reading.sentence, estimator
    assert own["limit_sentence"] != _bound(SCENARIOS[0], "ate").rva_reading.sentence


def test_an_experimental_estimate_withdraws_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    configuration = _configuration(SCENARIOS[0], "ate")
    read = interpretation.limit_causes
    rule = interpretation.PLUGIN_BOUND
    assert read("ovb_limit", rule, configuration, supported=False).estimate
    monkeypatch.setattr(interpretation, "_CAPPED_FEATURES", frozenset({"learned_rule"}))
    assert not read("ovb_limit", rule, configuration, supported=False).estimate
