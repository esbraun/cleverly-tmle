"""The ``ovb_limit`` rows that the gated cells of ``learned-rule-ovb-limits`` license (X11 (n2)).

Each row must name cells that passed in the committed ``properties.csv`` and cover the
configuration that a declared fit of each named cell records. Its event floor must lie
between the minimum and the 5th percentile of the smallest arm event count over the named
cells' property draws. The mutation controls show that a smaller fit, another learner or
another fold count stays descriptive, and that an experimental estimate under any of the rows
prints unlicensed (plan W17 (d)). The reporting cells S8 to S10 add no row, and their fits'
limits print unlicensed.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly.sensitivity.omitted_variable as ov
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    ESTIMATE_CAP_SENTENCE,
    VERDICT_EVIDENCE,
    FitConfiguration,
    VerdictEvidence,
    cap_by_estimate,
    event_count,
    fit_configuration,
)
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies import learned_rule_ovb_limits as study
from tests.studies import learned_rule_ovb_limits_properties as properties

pytestmark = pytest.mark.xdist_group("learned_rule_ovb_limits_registry")

#: A fixed draw and fold seed for each configuration fit, outside the declared streams.
CONFIGURATION_SEEDS = (123_457, 98_765)


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (study.STUDY.slug,)]


def _cells(row: VerdictEvidence) -> list[tuple[str, str]]:
    """Each ``(scenario, parameter label)`` a row names, in order and without repeats."""
    named: list[tuple[str, str]] = []
    for cell in row.study[1:]:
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


@cache
def _configuration(scenario: str, label: str) -> FitConfiguration:
    result, name = _result(scenario, label)
    return fit_configuration(result, name)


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
    assert len(row.study) > 1
    for cell in row.study[1:]:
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


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_the_declared_fit_prints_licensed_limits(row: VerdictEvidence) -> None:
    for scenario, label in _cells(row):
        result, name = _result(scenario, label)
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0)
        if bounds.limit_refusal is not None:
            continue
        assert bounds.limit_reading is not None and bounds.limit_reading.licensed, (
            scenario,
            label,
        )
        assert bounds.limit_reading.sentence == row.sentence


@pytest.mark.parametrize(
    "row",
    [row for row in _rows() if row.scope.min_event_count_min is not None],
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


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_a_smaller_fit_or_another_learner_or_fold_count_stays_descriptive(
    row: VerdictEvidence,
) -> None:
    # Deliberate-mutation controls: the row reaches no fit that no cell ran.
    scenario, label = _cells(row)[0]
    configuration = replace(
        _configuration(scenario, label),
        min_event_count=row.scope.min_event_count_min,
    )
    smaller = replace(configuration, n=configuration.n - 500)
    assert row.scope.mismatch(smaller) == f"n = {smaller.n} (below {row.scope.n_min})"
    other = replace(configuration, learners=("Lasso()", *configuration.learners[1:]))
    assert row.scope.mismatch(other) == "learner Lasso()"
    folds = "folds=3"
    assert row.scope.mismatch(replace(configuration, cross_fitting=folds)) == (
        f"cross-fitting {folds!r}"
    )


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.rule)
def test_an_experimental_estimate_under_any_row_prints_unlicensed(row: VerdictEvidence) -> None:
    """W17 (d): the cap withdraws every row's licence from an experimental estimate."""
    scenario, label = _cells(row)[0]
    configuration = replace(
        _configuration(scenario, label),
        min_event_count=row.scope.min_event_count_min,
    )
    reading = interpretation.resolve("ovb_limit", row.rule, configuration)
    assert reading.licensed
    features = tuple(row.rule.split("+"))
    capped = cap_by_estimate(reading, SimpleNamespace(label="experimental"), features)
    assert not capped.licensed and capped.sentence == ESTIMATE_CAP_SENTENCE


@pytest.mark.parametrize("scenario", law.REPORTING)
def test_a_reporting_cell_prints_unlicensed_limits(scenario: str) -> None:
    for parameter in law.PARAMETERS[scenario]:
        result, name = _result(scenario, parameter.label)
        assert result[name].support.label == "experimental"
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0)
        assert bounds.limit_reading is not None and not bounds.limit_reading.licensed
        assert bounds.limit_descriptive
