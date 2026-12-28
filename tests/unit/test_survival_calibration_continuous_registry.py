"""The registry rows that the censored PIT study licenses (X131 Part A).

Each row's scope must lie inside the passing size and power cells of the committed run, read
from ``gates.csv`` and the per-fit records in ``property-replicates.parquet``. A row licenses a
verdict on a ten-fold cross-fitted fit inside that scope and leaves every other fit descriptive.
One declared key is refitted to tie the recorded readings to the public reading.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest

from cleverly.survival.diagnostics import censored_pit, nuisance_report
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    CENSORED_PIT_INSTRUMENT,
    CENSORED_PIT_KIND,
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
from tests.studies import survival_calibration_continuous as study
from tests.studies.evidence.manifest import read_row_columns

ARTIFACTS = study.STUDY.artifacts
GATES = pd.read_csv(ARTIFACTS / study.GATES_ARTIFACT)
RUNS: tuple[str, str] = ("survival", "censoring")

#: The cells each rule names, by their roles in the declaration: the gated fitted-curve size
#: cells, and the power cells whose wrong model is that run's.
SIZE_CELLS = ("F1", "F2", "F3")
POWER_CELLS = {"survival": ("D1", "D4"), "censoring": ("D3", "D6")}


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if study.STUDY.slug in row.study_ids]


def _row(curve: str) -> VerdictEvidence:
    return next(row for row in _rows() if row.rule == curve)


def _alone(curve: str) -> VerdictEvidence:
    """The row with the caps that this study earns without ``calibration-columns``.

    Its cells fitted three covariates and main terms. ``test_calibration_columns_registry.py`` holds
    the wider caps of the row to the cells of that study.
    """
    row, width = _row(curve), len(laws.COVARIATES)
    return replace(
        row,
        scope=replace(
            row.scope,
            covariates_per_row_max=width / study.N,
            covariates_squared_per_row_max=width**2 / study.N,
            columns_squared_per_row_max=width**2 / study.N,
        ),
        studies=tuple(part for part in row.studies if part.study == study.STUDY.slug),
    )


@cache
def _records() -> pd.DataFrame:
    columns = [
        "cell",
        "record_replicate",
        "record_law",
        "record_n",
        *(f"record_{run}_{field}" for run in RUNS for field in ("p", "observed_share")),
    ]
    return pd.DataFrame(read_row_columns(ARTIFACTS / "property-replicates.parquet", columns))


def _configuration(cell: str, run: str, share: float) -> FitConfiguration:
    """The configuration a fit of ``cell`` records for one run, as the study declares it."""
    law = laws.LAWS[study.CELLS[cell].law]
    return FitConfiguration(
        method="ContinuousSurvivalTMLE",
        estimand_kind=CENSORED_PIT_KIND,
        outcome_family="competing_risks" if law.competing else "survival",
        treatment_kind="discrete",
        learners=("recorded by the study",),
        cross_fitting=f"folds={study.N_FOLDS}",
        inference=CENSORED_PIT_INSTRUMENT,
        known_mechanism=False,
        n=study.N,
        covariates_per_row=len(laws.COVARIATES) / study.N,
        fitted_columns=float(len(laws.COVARIATES)),  # main terms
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
    """Each gated cell of one run, keyed ``cell/run``, with its recorded shares and verdict."""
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
        assert row.instrument == CENSORED_PIT_INSTRUMENT
        assert row.rung == "L2" and not row.exact
        assert "no comparator" in row.theory


@pytest.mark.parametrize("curve", RUNS)
def test_each_row_names_its_size_and_power_cells(curve: str) -> None:
    row = _alone(curve)
    expected = {f"{cell}/{curve}" for cell in (*SIZE_CELLS, *POWER_CELLS[curve])}
    assert set(row.cells) == expected
    assert set(row.cells) == set(_cells(curve))
    # Each named cell is gated in the declaration with the role the row reads it in.
    for cell in SIZE_CELLS:
        assert study.CELLS[cell].role(curve) == study.SIZE
    for cell in POWER_CELLS[curve]:
        assert study.CELLS[cell].role(curve) == study.POWER


@pytest.mark.parametrize("curve", RUNS)
def test_the_blind_spot_and_oracle_cells_stay_out_of_the_rows(curve: str) -> None:
    # D2 and D5 (the omitted interaction) are ungated readings, the O cells fit nothing and
    # M1 reads a broken test: none of them is a row's evidence.
    named = {name.split("/")[0] for name in _alone(curve).cells}
    assert not named & {"D2", "D5", "O1", "O2", "O3", "M1"}
    for cell in ("D2", "D5"):
        assert study.CELLS[cell].role(curve) == study.READING


@pytest.mark.parametrize("curve", RUNS)
def test_each_row_lies_inside_its_passing_cells(curve: str) -> None:
    assert check_scope_containment(_alone(curve), _cells(curve)) == []


@pytest.mark.parametrize("curve", RUNS)
def test_failed_cells_would_withdraw_the_row(curve: str) -> None:
    # Deliberate-mutation control: every size cell, then every power cell, turned red.
    row = _alone(curve)
    for kind in ("size", "power"):
        cells = {
            name: replace(cell, passed=False) if cell.kind == kind else cell
            for name, cell in _cells(curve).items()
        }
        assert check_scope_containment(row, cells) == [
            f"{row.instrument}/{row.rule}: no passing {kind} cell"
        ]


def test_the_oracle_and_mutation_gates_pass() -> None:
    # The study-level gates the rows do not name: the true-curve sizes and the mutation.
    study_level = GATES.loc[
        GATES["cell"].isin(["O1", "O2", "O3", "M1"]) & (GATES["role"] != "reading")
    ]
    assert len(study_level) == 8
    assert set(study_level["verdict"]) == {"pass"}


@pytest.mark.parametrize("curve", RUNS)
def test_the_scalar_axes_match_the_size_cells(curve: str) -> None:
    scope = _row(curve).scope
    size = [cell for cell in _cells(curve).values() if cell.kind == "size"]
    assert scope.n_min == study.N
    assert scope.n_max is None
    assert scope.cross_fitting == frozenset({f"folds={study.N_FOLDS}"})
    assert scope.causes == frozenset({1, 2})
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
        ("covariates_squared_per_row_max", 1.01 * 9 / 2000),
        ("columns_squared_per_row_max", 1.01 * 9 / 2000),
        ("cross_fitting", frozenset({"folds=10", "folds=5"})),
        ("causes", frozenset({1, 2, 3})),
        ("observed_share_range", (0.10, 0.5705)),
        ("observed_share_range", (0.236, 0.80)),
        ("observed_share_range", None),
        ("in_sample_adaptive", True),
        ("coarsened", True),
    ],
)
def test_a_wider_row_fails_containment(axis: str, widened: Any) -> None:
    for curve in RUNS:
        row = _alone(curve)
        wider = replace(row, scope=replace(row.scope, **{axis: widened}))
        assert check_scope_containment(wider, _cells(curve)), (curve, axis)


@pytest.mark.parametrize("curve", RUNS)
def test_a_size_cells_configuration_is_licensed_and_its_neighbours_are_not(curve: str) -> None:
    fit = _cells(curve)[f"F1/{curve}"].configuration
    assert resolve(CENSORED_PIT_INSTRUMENT, curve, fit).licensed
    low, high = _row(curve).scope.observed_share_range or (0.0, 1.0)
    outside = {
        "in sample": replace(fit, cross_fitting="off"),
        "five folds": replace(fit, cross_fitting="folds=5"),
        "fewer rows": replace(fit, n=study.N - 1),
        "more covariates": replace(fit, covariates_per_row=9 / study.N),
        "more covariates for the square root of n": replace(
            fit, n=4 * study.N, covariates_per_row=17 / (4 * study.N)
        ),
        "three causes": replace(fit, causes=3),
        "lighter burden": replace(fit, observed_share=low - 0.01),
        "heavier burden": replace(fit, observed_share=high + 0.01),
        "in-sample adaptive library": replace(fit, in_sample_adaptive=True),
    }
    for name, other in outside.items():
        assert not resolve(CENSORED_PIT_INSTRUMENT, curve, other).licensed, name


def test_the_rows_state_the_measured_rates_and_the_blind_spot() -> None:
    survival, censoring = _row("survival").sentence, _row("censoring").sentence
    rates = GATES.set_index(["cell", "reading"])["rate"]
    f_survival = [rates[cell, "survival"] for cell in SIZE_CELLS]
    o_survival = [rates[cell, "survival"] for cell in ("O1", "O2", "O3")]
    blind = [rates[cell, "survival"] for cell in ("D2", "D5")]
    assert f"{min(f_survival):.3f} to {max(f_survival):.3f}" in survival
    assert f"{min(o_survival):.3f} to {max(o_survival):.3f}" in survival
    assert f"{round(100 * min(blind))}% to {round(100 * max(blind))}%" in survival
    f_censoring = [rates[cell, "censoring"] for cell in SIZE_CELLS]
    o_censoring = [rates[cell, "censoring"] for cell in ("O1", "O2", "O3")]
    assert f"{min(f_censoring):.3f} to {max(f_censoring):.3f}" in censoring
    assert f"{min(o_censoring):.3f} to {max(o_censoring):.3f}" in censoring
    power = {curve: [rates[cell, curve] for cell in POWER_CELLS[curve]] for curve in RUNS}
    for curve, sentence in (("survival", survival), ("censoring", censoring)):
        low, high = (round(100 * rate) for rate in sorted(power[curve]))
        assert (f"{low}% to {high}%" if low != high else f"{low}% of fits") in sentence
    assert "interaction" in survival and "interaction" in censoring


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
    # run recorded, a configuration the rows cover, and so a verdict.
    result, recorded = replayed
    readings = censored_pit(result)
    for curve, reading in readings.items():
        assert reading.p_value == pytest.approx(float(recorded[f"record_{curve}_p"]), rel=1e-6)
        fit = censored_pit_configuration(result, curve)
        # The covariate ratio the scope's cells assume is the real fit's.
        assert fit.covariates_per_row == pytest.approx(len(laws.COVARIATES) / study.N)
        assert fit.covariates_per_row == pytest.approx(3 / 2000)
        assert fit.fitted_columns == _configuration(cell="F2", run=curve, share=0.5).fitted_columns
        assert fit.observed_share == pytest.approx(
            float(recorded[f"record_{curve}_observed_share"]), abs=1e-12
        )
        resolution = resolve(CENSORED_PIT_INSTRUMENT, curve, fit)
        assert resolution.licensed
        assert reading.p_value is not None
        assert reading.passed is (False if reading.p_value < 0.05 else None)
        assert reading.reason is None
        # The licensed reading prints its row's sentence, with the measured rates.
        assert reading.scope_sentence == resolution.sentence
        assert resolution.evidence is not None
        assert reading.scope_sentence == resolution.evidence.sentence


def test_the_nuisance_report_reads_the_cap_on_squared_covariates(
    replayed: tuple[Any, pd.Series], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sixteen covariates at n = 4,000 keep p / n and pass the cap on its square, on both readers."""
    result, _ = replayed
    original = interpretation.censored_pit_configuration

    def crowded(result: Any, curve: str, *, local: bool = False) -> FitConfiguration:
        found = original(result, curve, local=local)
        return found if local else replace(found, n=4000, covariates_per_row=16 / 4000)

    monkeypatch.setattr(interpretation, "censored_pit_configuration", crowded)
    direct = censored_pit(result)
    report = nuisance_report(result).calibration
    for curve, reading in direct.items():
        assert reading.passed is None and reading.scope_sentence is None
        assert reading.reason is not None and "squared covariates per row 0.064" in reading.reason
        assert report[curve] == reading
    # Control: without the cap the same configuration is licensed.
    fit = crowded(result, "survival")
    scope = _row("survival").scope
    assert replace(scope, covariates_squared_per_row_max=None).covers(fit)


# ---- the hand-written numbers of the docs -------------------------------------------------------

DOCS = Path(__file__).resolve().parents[2] / "docs" / "technical-reference"


def _rates(cells: str, reading: str) -> list[float]:
    selected = GATES.loc[GATES["cell"].str.match(cells) & (GATES["reading"] == reading), "rate"]
    return sorted(float(value) for value in selected)


def _span(rates: list[float], digits: int) -> str:
    return f"{rates[0]:.{digits}f} to {rates[-1]:.{digits}f}"


def test_the_pages_state_the_committed_rates() -> None:
    """The method-evidence page and the technical reference quote ``gates.csv``: the size, oracle,
    power and blind-spot rates written by hand there are the run's, at the digits printed."""
    page, reference = (
        " ".join((DOCS / name).read_text().split())
        for name in (
            "method-evidence/survival-calibration-continuous.md",
            "continuous-time-survival.md",
        )
    )
    for reading in RUNS:
        assert _span(_rates(r"F\d$", reading), 4) in page, reading
        assert _span(_rates(r"O\d$", reading), 4) in page, reading
    rate = GATES.set_index(["cell", "reading"])["rate"]
    for cell, reading in (("D1", "survival"), ("D4", "survival"), ("D3", "censoring")):
        assert f"{rate[(cell, reading)]:.3f}" in page, cell
    assert f"{rate[('D6', 'censoring')]:.3f} (CWc)" in page
    blind = (rate[("D2", "survival")], rate[("D5", "survival")])
    assert f"INT in {blind[0]:.3f}" in page and f"INTc in {blind[1]:.3f}" in page
    power = sorted(
        rate[key]
        for key in (
            ("D1", "survival"),
            ("D4", "survival"),
            ("D3", "censoring"),
            ("D6", "censoring"),
        )
    )
    assert f"{power[0]:.3f} to {power[-1]:.3f} of fits" in reference
    assert f"{min(blind):.3f} to {max(blind):.3f} of fits" in reference
    survival_f, survival_o = _rates(r"F\d$", "survival"), _rates(r"O\d$", "survival")
    assert f"{survival_o[0]:.3f} to " in reference and f"{survival_f[0]:.3f} to " in reference
