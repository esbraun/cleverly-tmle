"""The registry rows that the part G limit coverage studies license (X82 SG).

Each named cell must have passed in ``properties.csv``. Its configuration in ``cells.csv``
must match the row, except that sparse-arm inference keeps an E-value limit descriptive.
The mutation controls show that a smaller fit or an in-sample adaptive learner stays
descriptive.

An ``ovb_limit`` row's event floor is read against the cell's 1,600 primary draws, not against
the one configuration draw: it must lie between their minimum and their 5th percentile, so
every licensed fit has an event count the coverage rows pooled.

The page keys that ``tests/studies/evidence/descriptions.py`` mirrors from the study modules
must resolve to declared cells.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    FitConfiguration,
    StudyCells,
    VerdictEvidence,
    fit_configuration,
    resolve,
)
from tests.studies import canonical_point_survival_hazard as survival_study
from tests.studies import evalue_limit_coverage as evalue_study
from tests.studies import ovb_limit_coverage as ovb_study
from tests.studies.evidence import descriptions
from tests.studies.evidence.seeds import stream_seed
from tests.unit import _verdict_record_support as record

STUDIES = {study.STUDY.slug: study for study in (ovb_study, evalue_study)}

#: The level each study read its limits at: 1.96 standard errors about each end of the bound,
#: which is one-sided .975, and the reported two-sided interval of the risk ratio.
LEVELS = {
    ovb_study.STUDY.slug: float(norm.cdf(ovb_study.TWO_SIDED)),
    evalue_study.STUDY.slug: 0.95,
}
#: The bias multiplier at which every O cell reads its bounds.
(STRENGTH,) = {spec.strength for spec in ovb_study.CELLS.values()}


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if not set(row.study_ids).isdisjoint(STUDIES)]


def _cited(row: VerdictEvidence) -> StudyCells:
    """The row's record of one of the two studies this module reads."""
    (record,) = [record for record in row.studies if record.study in STUDIES]
    return record


#: The axes that ``cells.csv`` predates (X320), as E4 declares its fit: one treatment held from
#: baseline, a risk of one static arm at visit 5, and the settings of
#: ``canonical_point_survival_hazard.fit``. A fresh fit below pins them.
E4_DESIGN: dict[str, Any] = {
    "decisions": 1,
    "horizon": 5,
    "survival_model": "hazard",
    "regimens": "static",
    "procedure": "hazards by node",
    "targeting": survival_study.ALGORITHM,
    "target": "one static plan",
}
#: Each of those axes, and the weights, with the scope field that restricts it.
E4_AXES = {
    "decisions": "decisions",
    "horizon": "horizons",
    "survival_model": "survival_models",
    "regimens": "regimens",
    "procedure": "procedures",
    "targeting": "targeting_schemes",
    "weighted": "weighted",
    "target": "targets",
}


def _configurations(slug: str) -> dict[str, FitConfiguration]:
    """The configuration each primary cell recorded, keyed ``<scenario>_<parameter>``."""
    table = pd.read_csv(STUDIES[slug].STUDY.artifacts / "cells.csv", keep_default_na=False)
    configurations: dict[str, FitConfiguration] = {}
    for row in table.itertuples():
        configurations[f"{row.scenario}_{row.parameter}"] = FitConfiguration(
            method=str(row.method),
            estimand_kind=str(row.estimand_kind),
            outcome_family=str(row.outcome_family),
            treatment_kind=str(row.treatment_kind),
            learners=tuple(str(row.learners).split(" | ")),
            cross_fitting=str(row.cross_fitting),
            inference=str(row.inference),
            known_mechanism=str(row.known_mechanism) == "True",
            n=int(row.n),
            covariates_per_row=float(row.covariates_per_row),
            min_event_count=None if row.min_event_count == "" else int(float(row.min_event_count)),
            clusters=None,
            arms=int(row.arms),
            nodes=None if row.nodes == "" else int(float(row.nodes)),
            strength=STRENGTH if slug == ovb_study.STUDY.slug else None,
            level=LEVELS[slug],
            **{
                **record.new_axes(
                    record.recorded(slug, str(row.scenario), str(row.parameter)),
                    weighted=str(row.weighted) == "True",
                ),
                **(E4_DESIGN if row.scenario == "E4" else {}),
            },
        )
    return configurations


def _named(row: VerdictEvidence) -> list[tuple[str, FitConfiguration]]:
    """Each named property cell with the primary configuration of its estimand."""
    configurations = _configurations(_cited(row).study)
    named = []
    for cell in _cited(row).cells:
        family, rest = cell.split("/", 1)
        assert family == "interval_calibration"
        estimand = rest.split("__", 1)[0]
        for end in ("_lower", "_upper"):
            estimand = estimand.removesuffix(end)
        named.append((cell, configurations[estimand]))
    return named


def test_the_studies_register_one_row_per_rule() -> None:
    found = {(row.instrument, row.rule) for row in _rows()}
    assert found == {
        ("ovb_limit", rule) for rule in ("response", "intermediate", "regime", "msm", "shift")
    } | {("evalue_limit", "stratum"), ("evalue_limit", "time_to_event")}
    assert all(row.rung == "L2" and not row.exact for row in _rows())


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.rule}")
def test_each_row_names_passing_cells(row: VerdictEvidence) -> None:
    properties = pd.read_csv(STUDIES[_cited(row).study].STUDY.artifacts / "properties.csv")
    passed = {
        f"{record.property}/{record.cell}": bool(record.property_passed)
        for record in properties.itertuples()
    }
    assert _cited(row).cells
    for cell in _cited(row).cells:
        assert passed[cell], cell


def _event_count(frame: pd.DataFrame) -> int:
    """The smallest count of events or non-events in any arm, over the observed rows.

    This mirrors ``cleverly.validation._interpretation.event_count`` on the frames of the
    O laws, which carry ``A``, ``Y`` and, for O1, the response indicator ``D``.
    """
    observed = frame["D"] == 1.0 if "D" in frame else pd.Series(True, index=frame.index)
    counts = []
    for arm in (0.0, 1.0):
        in_arm = observed & (frame["A"] == arm)
        events = int((frame.loc[in_arm, "Y"] > 0.5).sum())
        counts.extend((events, int(in_arm.sum()) - events))
    return min(counts)


@cache
def _primary_event_counts(cell: str) -> np.ndarray:
    """The event count of each primary draw of an O cell, from the declared seeds."""
    return np.array(
        [
            _event_count(ovb_study.draw_scenario(cell, ovb_study.PRIMARY_N, replicate)[0])
            for replicate in range(ovb_study.PRIMARY_REPLICATES)
        ]
    )


def _floored(row: VerdictEvidence) -> bool:
    return ovb_study.STUDY.slug in row.study_ids and row.scope.min_event_count_min is not None


@cache
def _shipped(slug: str) -> dict[str, FitConfiguration]:
    """The configuration of one fresh draw of each cell at the shipped code, keyed as the cells.

    ``cells.csv`` records the code of the run. The arm-count floor (X151-F5) came later, so only
    a fresh fit shows which cells the package still reports an interval for.
    """
    out: dict[str, FitConfiguration] = {}
    for scenario, rows in STUDIES[slug].SCENARIOS.items():
        frame, _ = STUDIES[slug].draw_from_seed(
            scenario, 2_000, stream_seed(STUDIES[slug].STUDY, "configuration", scenario)
        )
        fitted = STUDIES[slug].fit(scenario, frame)
        if slug == ovb_study.STUDY.slug:
            for label in ovb_study.CELLS[scenario].parameters:
                result, name = ovb_study.parameter_result(scenario, fitted, label)
                out[f"{scenario}_{label}"] = replace(
                    fit_configuration(result, name), strength=STRENGTH, level=LEVELS[slug]
                )
        else:
            for label in rows:
                name = label if scenario == "E3" else evalue_study.NUMERATOR
                out[f"{scenario}_{label}"] = replace(
                    fit_configuration(fitted, name), level=LEVELS[slug]
                )
    return out


def _uncovered(row: VerdictEvidence) -> dict[str, list[str]]:
    """The cited estimands whose fresh fit lies outside the row, with the axes that differ."""
    shipped = _shipped(_cited(row).study)
    cited = {cell.split("/", 1)[1].split("__", 1)[0] for cell in _cited(row).cells}
    names = {name.removesuffix("_lower").removesuffix("_upper") for name in cited}
    assert names
    floor = row.scope.min_event_count_min
    found = {}
    for name in sorted(names):
        configuration = shipped[name]
        if floor is not None:
            # The floor is read against every primary draw below; one draw does not decide it.
            configuration = replace(configuration, min_event_count=floor)
        if differences := row.scope.mismatches(configuration):
            found[name] = differences
    return found


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.rule}")
def test_a_fresh_fit_of_every_cited_cell_lies_inside_its_row(row: VerdictEvidence) -> None:
    assert _uncovered(row) == {}


@pytest.mark.parametrize(
    ("rule", "cell", "estimand", "named"),
    [
        (
            "intermediate",
            "interval_calibration/O2_cde_z1_lower__correctly_specified",
            "O2_cde_z1",
            ["inference status 'sparse_arm_plugin'"],
        ),
        (
            "stratum",
            "interval_calibration/E3_rr[V=2]__correctly_specified",
            "E3_rr[V=2]",
            ["estimand kind 'rr[V=2]'", "inference status 'sparse_arm_plugin'"],
        ),
    ],
)
def test_control_a_cell_below_the_arm_floor_cannot_be_cited(
    rule: str, cell: str, estimand: str, named: list[str]
) -> None:
    """Both cells passed before the arm-count floor, which now marks their intervals experimental."""
    (row,) = [item for item in _rows() if item.rule == rule]
    record = _cited(row)
    cited = replace(row, studies=(StudyCells(record.study, (*record.cells, cell)),))
    assert _uncovered(cited) == {estimand: named}


def _check_scope(row: VerdictEvidence, configuration: FitConfiguration) -> None:
    assert row.scope.mismatches(configuration) == []


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.rule}")
def test_each_row_covers_every_cell_it_names(row: VerdictEvidence) -> None:
    for _, configuration in _named(row):
        if _floored(row):
            # The floor is read against every primary draw below; one draw does not decide it.
            configuration = replace(configuration, min_event_count=row.scope.min_event_count_min)
        _check_scope(row, configuration)


@pytest.mark.parametrize("row", [row for row in _rows() if _floored(row)], ids=lambda row: row.rule)
def test_each_event_floor_lies_inside_the_primary_draws(row: VerdictEvidence) -> None:
    floor = row.scope.min_event_count_min
    assert floor is not None
    cells = {cell.split("/", 1)[1].split("_", 1)[0] for cell in _cited(row).cells}
    for cell in cells:
        counts = _primary_event_counts(cell)
        assert counts.min() <= floor <= np.percentile(counts, 5), (cell, floor)


def test_the_event_count_reads_the_recorded_configuration() -> None:
    # The mirror above must agree with the package's own count on the configuration draw.
    for cell, configuration in _configurations(ovb_study.STUDY.slug).items():
        scenario = cell.split("_", 1)[0]
        if configuration.min_event_count is None:
            continue
        frame, _ = ovb_study.draw_from_seed(
            scenario,
            ovb_study.PRIMARY_N,
            stream_seed(ovb_study.STUDY, "configuration", scenario),
        )
        assert _event_count(frame) == configuration.min_event_count, cell


def test_a_floor_above_the_fifth_percentile_fails() -> None:
    # Deliberate-mutation control: the old floor of 350 sat at the O4 median.
    counts = _primary_event_counts("O4")
    assert np.percentile(counts, 5) < 350


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.rule}")
def test_a_smaller_fit_or_an_in_sample_adaptive_learner_stays_descriptive(
    row: VerdictEvidence,
) -> None:
    # Deliberate-mutation controls: the row reaches no fit that no cell ran.
    _, configuration = _named(row)[0]
    smaller = replace(configuration, n=configuration.n - 500)
    assert row.scope.mismatch(smaller) == f"n = {smaller.n} (below {row.scope.n_min})"
    # X129 PR 4: another learner is not an axis; an in-sample one outside the Donsker
    # classes is.
    other = replace(configuration, learners=("Lasso()", *configuration.learners[1:]))
    assert row.scope.mismatch(other) is None
    adaptive = replace(configuration, in_sample_adaptive=True)
    assert row.scope.mismatch(adaptive) == "in-sample learner outside the Donsker classes"
    if row.instrument == "ovb_limit":
        crowded = replace(configuration, n=20_000, covariates_per_row=20 / 20_000)
        assert row.scope.mismatch(crowded) == "squared covariates per row 0.02"
    folded = replace(configuration, cross_fitting="folds=5")
    assert row.scope.mismatch(folded) == "cross-fitting 'folds=5'"


def _wider_than_its_cell(row: VerdictEvidence) -> list[str]:
    """The design axes on which an E-value row does not equal what its named cell recorded.

    :func:`check_scope_containment` cannot read this row: a coverage study has no power cell.
    """
    ((_, configuration),) = _named(row)
    return [
        axis
        for axis, field in E4_AXES.items()
        if getattr(row.scope, field) != {getattr(configuration, axis)}
    ]


def test_the_time_to_event_row_equals_its_cell_on_every_design_axis() -> None:
    (row,) = [item for item in _rows() if item.rule == "time_to_event"]
    assert _wider_than_its_cell(row) == []
    for axis, field in E4_AXES.items():
        # Deliberate-mutation controls: the restriction dropped, and one unmeasured value added.
        for scope in (None, getattr(row.scope, field) | {"unmeasured"}):
            wider = replace(row, scope=replace(row.scope, **{field: scope}))
            assert _wider_than_its_cell(wider) == [axis]


def test_the_page_keys_resolve_to_declared_cells() -> None:
    for study in STUDIES.values():
        declared = {cell for cells in study.PROPERTY_CELLS.values() for cell in cells}
        scenarios = {
            scenario
            for (slug, scenario) in descriptions.STUDY_SCENARIOS
            if slug == study.STUDY.slug
        }
        assert scenarios == set(study.SCENARIOS)
        for cell in declared:
            assert cell.split("_", 1)[0] in scenarios, cell


def test_the_estimate_cap_leaves_the_shipped_intermediate_row_licensed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W17 (c): the cap of a learned-rule limit by its estimate's label is scoped.

    The shipped O2 row (``intermediate``) licenses the limits at its study's configuration,
    and an experimental estimate there does not withdraw it, because the cap reads only the
    ``learned_rule`` and ``optimal_rule`` features and the bounds with no feature.  The control widens the cap to every
    reading, and the same row is then withdrawn, so a scope change fails here.
    """
    from cleverly.sensitivity import omitted_variable as ov
    from cleverly.validation import _interpretation as interpretation

    # What the capped reading of a learned rule says, on the shipped rows' instrument.
    said = "the study does not cover the estimate that these limits adjust"
    (row,) = [
        item for item in _rows() if item.instrument == "ovb_limit" and item.rule == "intermediate"
    ]
    _, configuration = _named(row)[0]
    assert interpretation.resolve("ovb_limit", "intermediate", configuration).licensed
    # The shipped path: ``_limit_reading`` reads the fit's configuration and its estimate's
    # support label, and forwards the fit's features to the cap.
    support = SimpleNamespace(label="experimental", reason="")
    estimate = type("Estimate", (), {"support": support})
    result = type("Result", (), {"__getitem__": lambda self, name: estimate()})()
    monkeypatch.setattr(interpretation, "fit_configuration", lambda *args: configuration)
    reading = ov._limit_reading(result, "ate_cde", ("intermediate",), "auto", STRENGTH, 0.975)
    assert reading is not None and reading.licensed
    assert said not in reading.sentence
    monkeypatch.setattr(interpretation, "_CAPPED_FEATURES", frozenset({"intermediate"}))
    widened = ov._limit_reading(result, "ate_cde", ("intermediate",), "auto", STRENGTH, 0.975)
    assert widened is not None and not widened.licensed
    assert said in widened.sentence


@pytest.mark.parametrize("scenario", ["E3", "E4"])
def test_a_fresh_study_fit_reads_its_own_evalue_row(scenario: str) -> None:
    """X129 PR 4: the recorded ``cells.csv`` holds neither scope flag, so a fresh fit of each
    E-value cell checks that its row's ``coarsened`` and ``in_sample_adaptive`` match the data
    the cell ran. Nonzero witness: E4's law censors, so a row that recorded every outcome
    would not cover it."""
    (row,) = (
        row
        for row in _rows()
        if row.instrument == "evalue_limit"
        and any(cell.split("/")[1].startswith(scenario) for cell in _cited(row).cells)
    )
    frame, _ = evalue_study.draw_from_seed(
        scenario, 2000, stream_seed(evalue_study.STUDY, "configuration", scenario)
    )
    result = evalue_study.fit(scenario, frame)
    # The study records each row's configuration this way (``evalue_limit_coverage``).
    for parameter in evalue_study.SCENARIOS[scenario]:
        name = parameter if scenario == "E3" else evalue_study.NUMERATOR
        configuration = replace(
            fit_configuration(result, name), level=1.0 - float(result.config.alpha_sig)
        )
        if name == "rr[V=2]":
            assert not resolve(row.instrument, row.rule, configuration).licensed
        else:
            _check_scope(row, configuration)
        if scenario == "E3":
            report = result.sensitivity.evalue(name)
            assert report.risk_ratio == result[name].psi
            assert report.limit_descriptive == (name == "rr[V=2]")
        if scenario == "E4":
            assert {axis: getattr(configuration, axis) for axis in E4_DESIGN} == E4_DESIGN
            assert not configuration.weighted
        assert configuration.coarsened == (scenario == "E4")
        assert not configuration.in_sample_adaptive
