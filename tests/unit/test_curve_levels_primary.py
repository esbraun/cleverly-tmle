"""X316 primary declarations, seed replay and paired failures, with no live fits."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest

from tests.studies import canonical_curve_levels as primary
from tests.studies import curve_levels as curves
from tests.studies.evidence import replication
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import replicate_seed
from tests.studies.evidence.study_imports import study_specific_imports
from tests.unit.test_curve_levels_design import _report


@pytest.fixture(autouse=True)
def _in_process_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a missing mock or ambient checkpoint dispatch a real fit."""

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("primary fixtures require explicit fakes and no worker")

    def inline(worker: Any, payloads: Any, *, n_jobs: int) -> list[Any]:
        assert n_jobs == 1
        return [worker(*payload) for payload in payloads]

    monkeypatch.setattr(replication, "checkpoint_root", lambda: None)
    monkeypatch.setattr(replication, "Parallel", forbidden)
    monkeypatch.setattr(replication, "map_parallel", inline)
    monkeypatch.setattr(curves, "draw_from_seed", forbidden)
    monkeypatch.setattr(curves, "fit", forbidden)


def test_primary_roster_and_streams() -> None:
    assert len(primary.PRIMARY_RECORDS) == 8
    assert sum(r.cells for r in primary.PRIMARY_RECORDS.values()) == 63
    seeds: set[int] = set()
    roots = {curves.stage_root(d, stage) for d in curves.WAVE_A for stage in curves._OFFSETS}
    for i, d in enumerate(curves.WAVE_A, 1):
        record = primary.PRIMARY_RECORDS[d.slug]
        assert record.seed == 3160001 + i * 100
        assert record.resampling_seed == record.seed + 4
        assert record.resampling_seed not in roots
        roots.add(record.resampling_seed)
        for j in range(1600):
            seed = replicate_seed(record, d.scenario, j)
            assert seed > 0 and seed not in seeds
            seeds.add(seed)


@pytest.mark.parametrize("design", curves.WAVE_A, ids=lambda d: d.slug)
def test_module_and_gates(design: curves.Design) -> None:
    record = primary.primary_record(design)
    runner = record.runner()
    assert record == runner.STUDY
    assert record.n == runner.PRIMARY_N == design.n
    assert record.replicates == runner.PRIMARY_REPLICATES == 1600
    assert record.reference is None and record.pending_reference is None
    assert record.implementation == "cleverly"
    assert record.failure_bound == {"cleverly": 0.01}
    assert record.publication_policy == "reporting"
    assert record.scenarios == {design.scenario: tuple(v.name for v in design.levels)}
    assert not record.point_only_scenarios and not record.reported_scenarios
    assert record.efficiency_bounds == {v.name: v.efficiency_sd for v in design.levels}
    assert {design.scenario: {v.name: v.truth for v in design.levels}} == runner.TRUTH
    assert runner.CONFIGURATION["row"] == design.row
    assert record.document.endswith(f"/{design.slug}.md")
    assert record.anchor == design.slug
    assert study_specific_imports([record.runner_module.replace(".", "/") + ".py"]) <= set(
        record.modules
    )
    margins = record.margins
    assert margins.confidence_level == 0.99 and margins.alpha == 0.05
    assert margins.standardized_bias == 0.25 and margins.coverage_floor == 0.90
    assert margins.se_ratio_sanity == (0.80, 1.20)
    assert margins.bootstrap_replicates == 10000
    with patch.object(curves, "draw_from_seed") as draw:
        frame, truth = runner.draw_scenario(design.scenario, design.n, 1599)
        draw.assert_called_once_with(design, design.n, curves.sample_seed(design, "primary", 1599))
        assert frame is draw.return_value and truth == runner.TRUTH[design.scenario]
        truth.clear()
        assert runner.TRUTH[design.scenario]
        with pytest.raises(KeyError):
            runner.draw_scenario("other", design.n, 0)
        with pytest.raises(ValueError, match="outside declared"):
            runner.draw_and_fit(replicates=1, n=design.n + 1)
        draw.assert_called_once()


def _fixture(design: curves.Design) -> tuple[MagicMock, tuple[curves.Observation, ...]]:
    result = _report(design)
    result.data.weights = np.array([1.0, 1.5]) if design.law == "survival" else np.ones(2)
    result.parameter_index = {v.name: (v.plan, None, v.visit) for v in design.levels}
    result.fits = {
        v.name: SimpleNamespace(
            regimen=SimpleNamespace(label=v.plan),
            cause=None,
            horizon=v.visit,
            steps=[SimpleNamespace(initial=np.array([0.1, 0.6]))],
            hazard=SimpleNamespace(
                targets=[(v.plan, None, v.visit)], initial_levels=[v.visit / 10]
            ),
        )
        for v in design.levels
    }
    vector = tuple(
        curves.Observation(v, v.truth + 0.01, 0.02, v.truth + (i % 2) * 0.001, v.truth + 0.03)
        for i, v in enumerate(design.levels)
    )
    for o in vector:
        estimate = result[o.level.name]
        estimate.psi = o.estimate
        estimate.std_error = o.std_error
        estimate.ci = (o.lower, o.upper)
    return result, vector


@pytest.mark.parametrize("design", curves.WAVE_A, ids=lambda d: d.slug)
def test_one_failure_costs_one_whole_vector(design: curves.Design) -> None:
    runner = primary.primary_record(design).runner()
    report, vector = _fixture(design)
    frames = [pd.DataFrame({"i": [i]}) for i in range(3)]
    with (
        patch.object(curves, "draw_from_seed", side_effect=frames) as draw,
        patch.object(
            curves, "fit", side_effect=[report, FloatingPointError("lost"), report]
        ) as fit,
        patch.object(curves, "extract", wraps=curves.extract) as extract,
    ):
        phase = runner.draw_and_fit(replicates=3, n=design.n, n_jobs=1)
    assert phase.samples is None and phase.truths is None
    assert draw.call_args_list == [
        call(design, design.n, curves.sample_seed(design, "primary", i)) for i in range(3)
    ]
    assert fit.call_args_list == [call(design, frame) for frame in frames]
    assert extract.call_args_list == [call(design, report)] * 2
    assert len(phase.failures) == 1
    lost = phase.failures.iloc[0]
    assert lost["class"] == "fitting_failure" and lost["replicates"] == "1"
    assert lost["scenarios"] == design.scenario
    assert lost["seed"] == str(curves.sample_seed(design, "primary", 1))
    rows = phase.rows
    assert tuple(rows.columns) == tuple(REPLICATE_COLUMNS)
    assert list(zip(rows.replicate, rows.estimand, strict=True)) == [
        (i, level.name) for i in (0, 2) for level in design.levels
    ]
    for row, obs in zip(rows.itertuples(), vector * 2, strict=True):
        assert row.n == design.n and row.truth == obs.level.truth
        assert row.estimate == row.inference_estimate == obs.estimate
        assert row.std_error == obs.std_error
        assert (row.ci_lower, row.ci_upper) == (obs.lower, obs.upper)
        assert row.covered == int(obs.lower <= obs.level.truth <= obs.upper)
        expected = 0.4 if design.law == "survival" else 0.35
        if design.owner == "hazard":
            expected = obs.level.visit / 10
        assert row.initial_estimate == pytest.approx(expected)


@pytest.mark.parametrize("defect", ["se", "estimate", "endpoints", "initial"])
def test_returned_numerical_failure_invalidates_middle_fit(defect: str) -> None:
    design = curves.WAVE_A[0]
    runner = primary.primary_record(design).runner()
    good, _ = _fixture(design)
    bad, _ = _fixture(design)
    name = design.levels[3].name
    if defect == "se":
        bad[name].std_error = 0
    elif defect == "estimate":
        bad[name].psi = np.nan
    elif defect == "endpoints":
        bad[name].ci = (0.2, 0.2)
    else:
        bad.fits[name].steps[0].initial[0] = np.nan
    with (
        patch.object(curves, "draw_from_seed", return_value=pd.DataFrame()) as draw,
        patch.object(curves, "fit", side_effect=[good, bad, good]) as fit,
    ):
        phase = runner.draw_and_fit(replicates=3, n=design.n, n_jobs=1)
    assert draw.call_count == fit.call_count == 3
    assert list(zip(phase.rows.replicate, phase.rows.estimand, strict=True)) == [
        (i, level.name) for i in (0, 2) for level in design.levels
    ]
    assert len(phase.failures) == 1
    lost = phase.failures.iloc[0]
    assert lost["class"] == "invalid_result" and lost["stage"] == "row check"
    assert lost["replicates"] == "1" and lost["scenarios"] == design.scenario
    assert lost["seed"] == str(curves.sample_seed(design, "primary", 1))


def test_structural_mismatch_stops_even_with_earlier_numerical_failure() -> None:
    design = curves.WAVE_A[0]
    report, _ = _fixture(design)
    report[design.levels[0].name].std_error = 0
    report[design.levels[-1].name].inference = "withheld"
    with (
        patch.object(curves, "draw_from_seed", return_value=pd.DataFrame()),
        patch.object(curves, "fit", return_value=report),
        pytest.raises(ValueError, match="unexpected target or inference"),
    ):
        primary.primary_record(design).runner().draw_and_fit(replicates=1, n=design.n, n_jobs=1)


def test_incomplete_vector_is_a_design_error() -> None:
    design = curves.WAVE_A[0]
    report, vector = _fixture(design)
    with (
        patch.object(curves, "draw_from_seed", return_value=pd.DataFrame()),
        patch.object(curves, "fit", return_value=report),
        patch.object(curves, "extract", return_value=vector[:2] + vector[3:]),
        pytest.raises(ValueError, match="wrong level vector"),
    ):
        primary.primary_record(design).runner().draw_and_fit(replicates=1, n=design.n, n_jobs=1)
