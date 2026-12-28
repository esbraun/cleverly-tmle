"""The registry rows that the local calibration study licenses (X131 Part B).

Each row's scope must lie inside the passing size and power cells of the committed run, read
from ``gates.csv`` and the per-fit records in ``property-replicates.parquet``. A row licenses a
verdict on a ten-fold cross-fitted fit, read with the default regressor, inside that scope and
leaves every other fit descriptive. One declared key is refitted to tie the recorded readings to
the public reading.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest

from cleverly.survival.diagnostics import local_calibration
from cleverly.validation._interpretation import (
    CENSORED_PIT_LOCAL_INSTRUMENT,
    CENSORED_PIT_LOCAL_KIND,
    EVENT_SHARE_STEP,
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    censored_pit_configuration,
    check_scope_containment,
    resolve,
)
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_local as study
from tests.studies.evidence.manifest import read_row_columns

ARTIFACTS = study.STUDY.artifacts
GATES = pd.read_csv(ARTIFACTS / study.GATES_ARTIFACT)
RUNS: tuple[str, str] = ("survival", "censoring")

#: The cells each rule names, by their roles in the declaration: the gated fitted-curve size
#: cells, and the power cells whose omitted interaction is that run's.
SIZE_CELLS = ("F1", "F2", "F3")
POWER_CELLS = {"survival": ("D1", "D2"), "censoring": ("D3", "D4")}


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if study.STUDY.slug in row.study_ids]


def _row(curve: str) -> VerdictEvidence:
    return next(row for row in _rows() if row.rule == curve)


@cache
def _records() -> pd.DataFrame:
    columns = [
        "cell",
        "record_replicate",
        "record_law",
        "record_n",
        *(f"record_{run}_{field}" for run in RUNS for field in ("p", "global_p", "observed_share")),
    ]
    return pd.DataFrame(read_row_columns(ARTIFACTS / "property-replicates.parquet", columns))


def _configuration(cell: str, run: str, share: float) -> FitConfiguration:
    """The configuration a fit of ``cell`` records for one run, as the study declares it."""
    law = study.law_of(study.CELLS[cell].law)
    return FitConfiguration(
        method="ContinuousSurvivalTMLE",
        estimand_kind=CENSORED_PIT_LOCAL_KIND,
        outcome_family="competing_risks" if law.competing else "survival",
        treatment_kind="discrete",
        learners=("recorded by the study",),
        cross_fitting=f"folds={study.N_FOLDS}",
        inference=CENSORED_PIT_LOCAL_INSTRUMENT,
        known_mechanism=False,
        n=study.N,
        covariates_per_row=len(laws.COVARIATES) / study.N,
        min_event_count=None,
        clusters=None,
        arms=2,
        nodes=None,
        causes=2 if law.competing else 1,
        variance=None,
        observed_share=share,
        # The study declares no weights, and a censored PIT names no treatment plan.
        weighted=False,
        target=None,
    )


def _cells(curve: str) -> dict[str, CalibrationCell]:
    """Each gated fitted cell of one run, keyed ``cell/run``, with its shares and verdict."""
    records = _records()
    cells: dict[str, CalibrationCell] = {}
    for gate in GATES.loc[
        (GATES["reading"] == curve) & GATES["role"].isin(["size", "power"])
    ].itertuples():
        cell = str(gate.cell)
        if study.CELLS[cell].oracle or study.CELLS[cell].mutation is not None:
            continue  # study-level gates: no fit, or a deliberately broken reading
        shares = records.loc[
            records["cell"] == f"{cell}__{curve}", f"record_{curve}_observed_share"
        ]
        kind: Literal["size", "power"] = "size" if gate.role == "size" else "power"
        cells[f"{cell}/{curve}"] = CalibrationCell(
            kind=kind,
            passed=gate.verdict == "pass",
            configuration=_configuration(cell, curve, float(shares.mean())),
            observed_shares=(float(shares.min()), float(shares.max())),
        )
    return cells


def test_the_study_registers_one_row_per_curve() -> None:
    assert sorted(row.rule for row in _rows()) == ["censoring", "survival"]
    for row in _rows():
        assert row.instrument == CENSORED_PIT_LOCAL_INSTRUMENT
        assert row.rung == "L2" and not row.exact
        assert "no comparator" in row.theory


@pytest.mark.parametrize("curve", RUNS)
def test_each_row_names_its_size_and_power_cells(curve: str) -> None:
    row = _row(curve)
    expected = {f"{cell}/{curve}" for cell in (*SIZE_CELLS, *POWER_CELLS[curve])}
    assert set(row.cells) == expected
    assert set(row.cells) == set(_cells(curve))
    for cell in SIZE_CELLS:
        assert study.CELLS[cell].role(curve) == study.SIZE
    for cell in POWER_CELLS[curve]:
        assert study.CELLS[cell].role(curve) == study.POWER
    # Each rule has a passing power cell for both outcome families (plan-B section 5).
    families = {study.law_of(study.CELLS[cell].law).competing for cell in POWER_CELLS[curve]}
    assert families == {False, True}


@pytest.mark.parametrize("curve", RUNS)
def test_readings_oracle_and_control_cells_stay_out_of_the_rows(curve: str) -> None:
    named = {name.split("/")[0] for name in _row(curve).cells}
    assert not named & {"O1", "O2", "O3", "M1", "M2", "L1", "D5", "D5c", "D6", "D7"}


@pytest.mark.parametrize("curve", RUNS)
def test_each_row_lies_inside_its_passing_cells(curve: str) -> None:
    assert check_scope_containment(_row(curve), _cells(curve)) == []


@pytest.mark.parametrize("curve", RUNS)
def test_failed_cells_would_withdraw_the_row(curve: str) -> None:
    # Deliberate-mutation control: every size cell, then every power cell, turned red.
    row = _row(curve)
    for kind in ("size", "power"):
        cells = {
            name: replace(cell, passed=False) if cell.kind == kind else cell
            for name, cell in _cells(curve).items()
        }
        assert check_scope_containment(row, cells) == [
            f"{row.instrument}/{row.rule}: no passing {kind} cell"
        ]


def test_the_study_level_gates_pass() -> None:
    # The gates the rows do not name: the true-curve sizes, the mutation and the M2 control.
    study_level = GATES.loc[
        GATES["cell"].isin(["O1", "O2", "O3", "M1", "M2"]) & (GATES["role"] != "reading")
    ]
    assert len(study_level) == 9
    assert set(study_level["verdict"]) == {"pass"}
    assert "defect suspect" not in set(GATES["verdict"])


@pytest.mark.parametrize("curve", RUNS)
def test_the_scalar_axes_match_the_size_cells(curve: str) -> None:
    scope = _row(curve).scope
    size = [cell for cell in _cells(curve).values() if cell.kind == "size"]
    assert scope.n_min == study.N
    assert scope.n_max is None
    assert scope.covariates_per_row_max == len(laws.COVARIATES) / study.N
    assert scope.cross_fitting == frozenset({f"folds={study.N_FOLDS}"})
    assert scope.causes == frozenset({1, 2})
    assert scope.inference == frozenset({CENSORED_PIT_LOCAL_INSTRUMENT})
    assert scope.estimand_kinds == frozenset({CENSORED_PIT_LOCAL_KIND})
    assert not scope.in_sample_adaptive and not scope.coarsened
    assert scope.observed_share_range is not None
    low, high = scope.observed_share_range
    lowest = min(cell.observed_shares[0] for cell in size if cell.observed_shares)
    highest = max(cell.observed_shares[1] for cell in size if cell.observed_shares)
    # The covered range holds every size fit's share, rounded outward to the grid.
    assert lowest - EVENT_SHARE_STEP < low <= lowest
    assert highest <= high < highest + EVENT_SHARE_STEP


@pytest.mark.parametrize(
    "axis, widened",
    [
        ("n_min", 1000),
        ("covariates_per_row_max", 0.002),
        ("cross_fitting", frozenset({"folds=10", "folds=5"})),
        ("causes", frozenset({1, 2, 3})),
        ("observed_share_range", (0.10, 0.5685)),
        ("observed_share_range", (0.2355, 0.80)),
        ("observed_share_range", None),
        ("in_sample_adaptive", True),
        ("coarsened", True),
    ],
)
def test_a_wider_row_fails_containment(axis: str, widened: Any) -> None:
    for curve in RUNS:
        row = _row(curve)
        wider = replace(row, scope=replace(row.scope, **{axis: widened}))
        assert check_scope_containment(wider, _cells(curve)), (curve, axis)


@pytest.mark.parametrize("curve", RUNS)
def test_a_size_cells_configuration_is_licensed_and_its_neighbours_are_not(curve: str) -> None:
    fit = _cells(curve)[f"F1/{curve}"].configuration
    assert resolve(CENSORED_PIT_LOCAL_INSTRUMENT, curve, fit).licensed
    low, high = _row(curve).scope.observed_share_range or (0.0, 1.0)
    outside = {
        "in sample": replace(fit, cross_fitting="off"),
        "five folds": replace(fit, cross_fitting="folds=5"),
        "fewer rows": replace(fit, n=study.N - 1),
        "more covariates": replace(fit, covariates_per_row=4 / study.N),
        "three causes": replace(fit, causes=3),
        "lighter burden": replace(fit, observed_share=low - 0.01),
        "heavier burden": replace(fit, observed_share=high + 0.01),
        "in-sample adaptive library": replace(fit, in_sample_adaptive=True),
        "the global test's kind": replace(fit, estimand_kind="continuous:censored_pit"),
    }
    for name, other in outside.items():
        assert not resolve(CENSORED_PIT_LOCAL_INSTRUMENT, curve, other).licensed, name


def _rate(cell: str, reading: str) -> float:
    return float(GATES.set_index(["cell", "reading"])["rate"][cell, reading])


def _global_rate(cell: str, reading: str) -> float:
    records = _records()
    p = records.loc[records["cell"] == f"{cell}__{reading}", f"record_{reading}_global_p"]
    return float((p < 0.05).mean())


def _span(values: list[float], digits: int) -> str:
    low, high = min(values), max(values)
    return f"{low:.{digits}f} to {high:.{digits}f}"


def _percent(values: list[float]) -> str:
    low, high = (round(100 * value) for value in (min(values), max(values)))
    return f"{low}% to {high}%" if low != high else f"{low}%"


def test_the_rows_state_the_measured_rates() -> None:
    for curve in RUNS:
        sentence = _row(curve).sentence
        assert _span([_rate(cell, curve) for cell in SIZE_CELLS], 3) in sentence, curve
        assert _span([_rate(cell, curve) for cell in ("O1", "O2", "O3")], 3) in sentence, curve
        assert f"({_rate('L1', curve):.3f} at n = 8,000)" in sentence, curve
        power = [_rate(cell, curve) for cell in POWER_CELLS[curve]]
        assert f"in {_percent(power)} of fits" in sentence, curve
        missed = [_global_rate(cell, curve) for cell in POWER_CELLS[curve]]
        assert f"global censored PIT rejected {_percent(missed)} of them" in sentence, curve
        assert "interaction" in sentence


@pytest.fixture(scope="module")
def replayed() -> tuple[Any, pd.Series]:
    """Replicate 0 of F2, the two-cause size cell, refitted from its declared key."""
    cell, index = "F2", 0
    spec = study.CELLS[cell]
    frame = study.draw(spec.law, index, study.STREAMS[cell], cell)
    result = study.fit(spec.law, frame, study.fit_seed(study.STREAMS[cell], cell, index))
    records = _records()
    recorded = records.loc[
        (records["cell"] == f"{cell}__survival") & (records["record_replicate"] == index)
    ].iloc[0]
    return result, recorded


def test_a_declared_key_reads_its_record_and_is_licensed(replayed: tuple[Any, pd.Series]) -> None:
    # The public reading of a refitted declared key: the same p-values and observed shares the
    # run recorded, a configuration the rows cover, and so a verdict with the row's sentence.
    result, recorded = replayed
    readings = local_calibration(result)
    assert tuple(readings) == RUNS
    for curve, reading in readings.items():
        assert reading.p_value == pytest.approx(float(recorded[f"record_{curve}_p"]), rel=1e-6)
        fit = censored_pit_configuration(result, curve, local=True)
        assert fit.covariates_per_row == pytest.approx(len(laws.COVARIATES) / study.N)
        assert fit.observed_share == pytest.approx(
            float(recorded[f"record_{curve}_observed_share"]), abs=1e-12
        )
        resolution = resolve(CENSORED_PIT_LOCAL_INSTRUMENT, curve, fit)
        assert resolution.licensed
        assert reading.p_value is not None
        assert reading.passed is (False if reading.p_value < 0.05 else None)
        assert reading.scope_sentence == resolution.sentence
        assert resolution.evidence is not None
        assert reading.scope_sentence == resolution.evidence.sentence


def test_an_explicit_regressor_prints_no_verdict(replayed: tuple[Any, pd.Series]) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    result, _ = replayed
    for reading in local_calibration(result, regressor=HistGradientBoostingRegressor()).values():
        assert reading.passed is None
        assert reading.scope_sentence is None


# ---- the hand-written numbers of the docs -------------------------------------------------------

DOCS = Path(__file__).resolve().parents[2] / "docs" / "technical-reference"


def _flat(page: Path) -> str:
    """The page's text on one line, so that a re-wrapped paragraph reads the same."""
    return " ".join(page.read_text().split())


def test_the_pages_state_the_committed_rates() -> None:
    """The method-evidence page, the grid row and the technical reference quote ``gates.csv`` and
    the records: the size, oracle, power, global-test and control rates written by hand there are
    the run's, at the digits printed, in the phrases that name them."""
    page = _flat(DOCS / "method-evidence" / "survival-calibration-local.md")
    grid = next(
        line
        for line in (DOCS / "method-evidence" / "validation-grid.md").read_text().splitlines()
        if "(survival-calibration-local.md)" in line
    )
    reference = _flat(DOCS / "continuous-time-survival.md")
    for curve in RUNS:
        assert _span([_rate(cell, curve) for cell in SIZE_CELLS], 4) in page, curve
        assert _span([_rate(cell, curve) for cell in ("O1", "O2", "O3")], 4) in page, curve
    power = {cell: _rate(cell, curve) for curve, cells in POWER_CELLS.items() for cell in cells}
    missed = {
        cell: _global_rate(cell, curve) for curve, cells in POWER_CELLS.items() for cell in cells
    }
    assert (
        f"{power['D1']:.3f} (INT55) and {power['D2']:.3f} (INT55c) of fits on the survival run"
        in page
    )
    assert f"{power['D3']:.3f} (CINT) and {power['D4']:.3f} (CINTc)" in page
    rejected = ", ".join(f"{missed[cell]:.3f}" for cell in ("D1", "D2", "D3"))
    assert f"rejected {rejected} and {missed['D4']:.3f}" in page
    assert f"in {_rate('M2', 'survival'):.3f} of fits against D1's {power['D1']:.3f}" in page
    others = [
        _rate(cell, run)
        for cell in ("D1", "D2", "D3", "D4", "D5", "D5c", "D6", "D7")
        for run in RUNS
        if study.CELLS[cell].role(run) == study.READING and study.CELLS[cell].null(run)
    ]
    assert f"reject in {_span(others, 3)} of fits" in page
    fitted = [_rate(cell, run) for cell in SIZE_CELLS for run in RUNS]
    oracle = [_rate(cell, run) for cell in ("O1", "O2", "O3") for run in RUNS]
    spans = (
        f"fitted-curve rates {_span(fitted, 3)}, true-curve rates {_span(oracle, 3)}",
        f"in {_span(list(power.values()), 3)} of fits where the global censored PIT rejects "
        f"{_span(list(missed.values()), 3)}",
        f"drops D1's detection to {_rate('M2', 'survival'):.3f}",
    )
    for span in spans:
        assert span in grid, span
    assert (
        f"rejection rate of {_span(fitted, 3)} in each run, and {_span(oracle, 3)} on the true"
        in reference
    )
    assert f"omits in {_span(list(power.values()), 3)} of fits" in reference
    assert f"rejected {_span(list(missed.values()), 3)} of the same fits" in reference
