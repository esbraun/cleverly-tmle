"""Each calibrated row covers what its own study's fits ran, and no more (X322).

``check_scope_containment`` compares a refutation row with a study's passing size and power
cells, and the registry test of each study calls it. A coverage row of a limit or a tilt has no
power cell, so this module compares the axes of X322 on every row, of both kinds, with a fresh
fit of each cell the row names. The committed ``weighted`` column is read beside the fit where a
study recorded one.
"""

from __future__ import annotations

import copy
import csv
import re
import warnings
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cleverly.sensitivity.marginal import MSM_BOUND_INSTRUMENT
from cleverly.sensitivity.missingness import TILT_INTERVAL_INSTRUMENT
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    _DECLARED_BOUNDS,
    UNNAMED,
    VERDICT_EVIDENCE,
    FitConfiguration,
    VerdictEvidence,
    fit_configuration,
    plain_mismatches,
    resolve,
)
from tests.unit import _verdict_record_support as record

pytestmark = pytest.mark.xdist_group("verdict_settings")

#: The studies whose configurations are of hazards, not of an estimate. Their registry tests
#: refit a declared key and compare the whole record.
HAZARD_STUDIES = frozenset(
    {"survival-calibration-continuous", "survival-calibration-local", "longitudinal-calibration"}
)
#: The instruments whose rows name coverage cells and no power cell.
LIMITS = frozenset({"ovb_limit", "evalue_limit", MSM_BOUND_INSTRUMENT, TILT_INTERVAL_INSTRUMENT})
#: The property families whose cells are named ``<scenario>_<parameter>``.
COVERAGE_FAMILIES = frozenset(
    {"interval_calibration", "default_level_coverage", "upper_level_coverage"}
)
#: The studies whose cells declared :data:`_DECLARED_BOUNDS`.
BOUNDED = frozenset({"O1", "O2", "O3", "O4", "O5", "E3"})


def _cell(slug: str, name: str) -> tuple[str, str | None]:
    """The study's cell and parameter label behind one entry of a row's ``study``."""
    if slug == "missingness-tilt-inference":
        _, scenario, estimand = name.split("/", 2)
        return scenario, estimand.split("[", 1)[0]
    if slug == "learner-assessment-reassignment":
        return name, None
    family, rest = name.split("/", 1)
    head = rest.split("__", 1)[0]
    if family not in COVERAGE_FAMILIES:
        return head, None
    if slug == "omitted-variable-bound-plugin-se":
        scenario, label, _ = head.rsplit("_", 2)
        return scenario, label
    scenario, label = head.split("_", 1)
    if scenario == "E4":
        return scenario, None
    return scenario, re.sub("_(lower|upper)$", "", label)


ROWS = [row for row in VERDICT_EVIDENCE if not row.exact and row.study_ids[0] not in HAZARD_STUDIES]


def _row_id(row: VerdictEvidence) -> str:
    return f"{row.instrument}-{row.rule}-{_cell(row.study_ids[0], row.cells[0])[0]}"


def _cells(row: VerdictEvidence) -> list[tuple[str, str, str | None]]:
    """The study, the scenario and the estimate of every cell the row cites."""
    named = [
        (part.study, *_cell(part.study, name))
        for part in row.studies
        for name in part.cells
        if "gamma2__" not in name
    ]
    return list(dict.fromkeys(named))


def _measured(row: VerdictEvidence) -> Iterator[FitConfiguration]:
    """Every configuration the row's committed cells speak for."""
    for slug, cell, label in _cells(row):
        for fit in record.ran(slug, cell, label):
            yield fit
            if cell in BOUNDED:
                # ``test_the_declared_bounds_change_nothing`` ties the two.
                assert fit.procedure is not None
                kept = [text for text in _parts(fit.procedure) if text != _DECLARED_BOUNDS]
                yield replace(fit, procedure=", ".join(kept) or None)


def _parts(procedure: str) -> list[str]:
    """The settings of a procedure text; the pair of bounds holds a comma of its own."""
    return re.split(r", (?![\d.]+\))", procedure)


def _differences(row: VerdictEvidence) -> list[str]:
    """The axes of X322 on which a row covers anything but what its cells ran."""
    fits = list(_measured(row))
    wrong = []
    for axis, field in record.AXES.items():
        ran = {getattr(fit, axis) for fit in fits}
        covered = getattr(row.scope, field)
        if axis == "ratio_route" and ran == {None} and covered is None:
            continue
        # A longitudinal row names no scheme as ``None``; a continuous-time fit has none.
        if axis == "targeting" and ran == {None} and covered is None:
            continue
        if covered != ran:
            wrong.append(axis)
    return wrong


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_a_row_covers_what_its_cells_ran(row: VerdictEvidence) -> None:
    assert _differences(row) == []
    assert UNNAMED not in (row.scope.targets or ())


@pytest.mark.parametrize("axis", ["weighted", "target", "procedure", "targeting"])
@pytest.mark.parametrize("change", ["dropped", "widened"])
def test_a_row_dropped_or_widened_on_an_axis_is_caught(axis: str, change: str) -> None:
    field = record.AXES[axis]
    for row in ROWS:
        covered = getattr(row.scope, field)
        if covered is None:
            continue
        other: Any = (not next(iter(covered))) if axis == "weighted" else "another"
        value = None if change == "dropped" else covered | {other}
        if change == "dropped" and axis == "targeting" and covered == {None}:
            continue
        moved = replace(row, scope=replace(row.scope, **{field: value}))
        assert _differences(moved) == [axis], _row_id(row)


@pytest.mark.parametrize("axis", ["weighted", "target", "procedure"])
def test_a_study_that_ran_something_else_is_caught(
    axis: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The comparison reads the study's own fit, so a change there moves the verdict."""
    other: Any = {"target": "another", "procedure": f"{_DECLARED_BOUNDS}, another"}.get(axis)
    actual = record.recorded

    def changed(slug: str, cell: str, label: str | None = None) -> FitConfiguration:
        fit = actual(slug, cell, label)
        return replace(fit, **{axis: not fit.weighted if axis == "weighted" else other})

    monkeypatch.setattr(record, "recorded", changed)
    for row in ROWS:
        assert axis in _differences(row), _row_id(row)


@pytest.mark.parametrize(
    "slug",
    [
        "refuter-calibration-point",
        "ovb-limit-coverage",
        "evalue-limit-coverage",
        "marginal-bound-limit-coverage",
        "missingness-tilt-inference",
    ],
)
def test_the_raw_curve_rests_on_the_ledger(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the ledger's entry a row may not cover the curve that only its old run read."""
    rows = [row for row in ROWS if row.study_ids[0] == slug]
    raw = [
        row
        for row in rows
        if any(interpretation._RAW_CURVE in (text or "") for text in row.scope.procedures or ())
    ]
    assert raw and record.predates_calibration(slug)
    ledger = record.recorded_before.dated()
    ledger.pop(slug.replace("-", "_"))
    monkeypatch.setattr(record.recorded_before, "dated", lambda: ledger)
    for row in rows:
        assert _differences(row) == (["procedure"] if row in raw else []), _row_id(row)


def test_no_other_study_covers_the_raw_curve() -> None:
    for row in ROWS:
        if not record.predates_calibration(row.study_ids[0]):
            texts = row.scope.procedures or ()
            assert not any(interpretation._RAW_CURVE in (text or "") for text in texts)


# ---- what the committed tables say ----------------------------------------------------------


def _tables() -> dict[str, list[dict[str, str]]]:
    """The committed ``cells.csv`` of each study that recorded the weights."""
    out = {}
    for study in (
        record.point_study,
        record.band_study,
        record.ovb_study,
        record.evalue_study,
        record.marginal_study,
        record.survival_study,
    ):
        path = study.STUDY.artifacts / "cells.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            table = list(csv.DictReader(handle))
        if "weighted" in table[0]:
            out[study.STUDY.slug] = table
    return out


def test_the_committed_tables_record_the_weights_the_rows_name() -> None:
    tables = _tables()
    assert {
        "refuter-calibration-point",
        "refuter-calibration-band",
        "ovb-limit-coverage",
        "evalue-limit-coverage",
        "marginal-bound-limit-coverage",
    } <= set(tables)
    for slug, table in tables.items():
        ran = {line["weighted"] == "True" for line in table}
        for row in ROWS:
            if row.study_ids[0] == slug:
                assert row.scope.weighted == ran, (slug, row.rule)


def test_each_tilt_row_names_the_weights_its_scenario_declares() -> None:
    scenarios = record.tilt_study.SCENARIOS
    assert {scenario.weighted for scenario in scenarios.values()} == {False, True}
    for row in ROWS:
        if row.instrument == TILT_INTERVAL_INSTRUMENT:
            assert row.scope.weighted == {scenarios[cell].weighted for _, cell, _ in _cells(row)}


# ---- the measured fits ----------------------------------------------------------------------


def _reading(row: VerdictEvidence, fit: FitConfiguration) -> FitConfiguration:
    """``fit`` with what the instrument itself declares when it resolves a reading."""
    scope = row.scope
    values: dict[str, Any] = {}
    if scope.replicates is not None:
        values["replicates"] = next(iter(scope.replicates))
    if scope.placebo_draws is not None:
        values["placebo_draw"] = next(iter(scope.placebo_draws))
    if scope.strength_max is not None:
        values["strength"] = scope.strength_max
    if scope.tilts is not None:
        values["tilt"] = 1.0
    if scope.levels is not None:
        values["level"] = 0.95 if 0.95 in scope.levels else next(iter(scope.levels))
    if scope.min_event_count_min is not None:
        # The floor of each row is read against every draw of its study by the registry test.
        values["min_event_count"] = max(scope.min_event_count_min, fit.min_event_count or 0)
    if row.instrument == "negative_control_outcome" and "gaussian" in scope.outcome_families:
        # A control reading is scoped by the control's own family.
        values |= {"outcome_family": "gaussian", "min_event_count": None}
    return replace(fit, **values)


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_a_measured_fit_keeps_its_verdict(row: VerdictEvidence) -> None:
    kept = 0
    for slug, cell, label in _cells(row):
        for ran in record.ran(slug, cell, label):
            fit = _reading(row, ran)
            if cell.endswith("P-ins"):
                # The in-sample arm shows that the reading detects an understated SE.
                assert not resolve(row.instrument, row.rule, fit).licensed
                continue
            if fit.inference == "sparse_arm_plugin":
                # An arm with too little support for the plug-in standard error. A limit row cites
                # no such cell.
                assert slug == "learner-assessment-reassignment", (slug, cell, label)
                fit = replace(fit, inference="influence_curve")
            else:
                kept += 1
            reading = resolve(row.instrument, row.rule, fit)
            assert reading.licensed, (cell, label, reading.sentence)
    assert kept or row.study_ids[0] == "learner-assessment-reassignment"


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_changing_one_setting_withdraws_the_licence_and_names_it(row: VerdictEvidence) -> None:
    named = {
        "weighted": "weighted",
        "target": "declared target",
        "procedure": "procedure",
        "ratio_route": "density ratio method",
    }
    influence = next(iter(row.scope.inference or {"influence_curve"}))
    fits = (
        replace(_reading(row, record.ran(slug, cell, label)[0]), inference=influence)
        for slug, cell, label in _cells(row)
    )
    # The first reassignment row names two sizes, and its covariate bound leaves out the smaller.
    fit = next(fit for fit in fits if row.scope.mismatches(fit) == [])
    for axis, words in named.items():
        if axis == "ratio_route" and fit.ratio_route is None:
            continue
        value: Any = not fit.weighted if axis == "weighted" else "another"
        changed = replace(fit, **{axis: value})
        assert row.scope.mismatches(changed) == [f"{words} {value!r}"]
        assert len(plain_mismatches(row.scope, changed)) == 1
        sentence = resolve(row.instrument, row.rule, changed)
        assert not sentence.licensed


# ---- the two texts that a row covers with and without ----------------------------------------


@pytest.mark.parametrize("cell", sorted(BOUNDED))
def test_the_declared_bounds_change_nothing(cell: str) -> None:
    """The rows of these cells cover ``g_bounds="auto"`` because both give one fit."""
    slug = "evalue-limit-coverage" if cell == "E3" else "ovb-limit-coverage"
    rows = [row for row in ROWS if row.study_ids[0] == slug]
    labels = [
        label for row in rows for study, name, label in _cells(row) if (study, name) == (slug, cell)
    ]
    for label in labels:
        declared, estimand = record.read(slug, cell, label)
        estimator = declared.estimator
        assert tuple(estimator.g_bounds) == (0.01, 0.99)
        estimator = _copied(estimator, g_bounds="auto")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            level = {"intermediate_value": int(str(label)[-1])} if cell == "O2" else {}
            refitted = estimator.refit(declared.data, **level)
        default = refitted.single() if hasattr(refitted, "single") else refitted
        assert _DECLARED_BOUNDS not in (fit_configuration(default, estimand).procedure or "")
        one, other = declared.estimates[estimand], default.estimates[estimand]
        assert other.psi == pytest.approx(one.psi, abs=1e-9 * one.std_error)
        assert other.std_error == pytest.approx(one.std_error, rel=1e-9)
        assert np.isfinite(one.psi)


def _copied(estimator: Any, **settings: Any) -> Any:
    out = copy.copy(estimator)
    for name, value in settings.items():
        assert hasattr(out, name)
        setattr(out, name, value)
    return out
