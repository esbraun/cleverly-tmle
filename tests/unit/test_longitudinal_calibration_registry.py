"""The registry rows that the path calibration study licenses (X131 Part C).

Each row's scope must lie inside the passing size and power cells of the committed run, read from
``gates.csv`` and the per-key records in ``property-replicates.parquet``. A row licenses a verdict
on a ten-fold cross-fitted fit, read with the default regressor where it regresses, inside that
scope; every other fit reads descriptive. Declared keys of LF1, LF5, LF6, LF7 and CF1 are refitted
to tie the recorded readings and the declared configurations to the public readings.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.diagnostics import censored_pit, local_calibration
from cleverly.validation._interpretation import (
    EVENT_SHARE_STEP,
    PATH_PIT_INSTRUMENT,
    PATH_PIT_KIND,
    PATH_STEP_INSTRUMENT,
    PATH_STEP_KIND,
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    check_scope_containment,
    path_calibration_configuration,
    resolve,
)
from tests.studies import _longitudinal_calibration_laws as laws
from tests.studies import longitudinal_calibration as study
from tests.studies.evidence.manifest import read_row_columns

pytestmark = pytest.mark.xdist_group("longitudinal_calibration_registry")

ARTIFACTS = study.STUDY.artifacts
GATES = pd.read_csv(ARTIFACTS / "gates.csv")
LD_WIDTH = 7  # W, L1 and L2 to L6
CT_WIDTH = 3  # W1, W2 and L
COLUMNS = (
    7  # main terms: those of LD, or those of CT and the four that its models read of the visits
)

#: Each licensed row: (instrument, clock, method) to its size cell and its power cell.
ROWS: dict[tuple[str, str, str], tuple[str, str]] = {
    (PATH_PIT_INSTRUMENT, "survival", "LTMLE"): ("LF1", "LF4h"),
    (PATH_STEP_INSTRUMENT, "survival", "LTMLE"): ("LF1", "LF2"),
    (PATH_PIT_INSTRUMENT, "censoring", "LTMLE"): ("LF1", "LF4c"),
    (PATH_STEP_INSTRUMENT, "censoring", "LTMLE"): ("LF1", "LF3"),
    (PATH_PIT_INSTRUMENT, "survival", "ContinuousLongitudinalTMLE"): ("CF1", "CF5d"),
    (PATH_STEP_INSTRUMENT, "survival", "ContinuousLongitudinalTMLE"): ("CF1", "CF2"),
    (PATH_PIT_INSTRUMENT, "censoring", "ContinuousLongitudinalTMLE"): ("CF1", "CF5c"),
    (PATH_STEP_INSTRUMENT, "censoring", "ContinuousLongitudinalTMLE"): ("CF1", "CF3"),
    (PATH_STEP_INSTRUMENT, "visit", "ContinuousLongitudinalTMLE"): ("CF1", "CF4"),
}
#: The M4 control of each per-step power cell.
CONTROLS = {"LF2": "M4-LF2", "LF3": "M4-LF3", "CF2": "M4-CF2", "CF3": "M4-CF3", "CF4": "M4-CF4"}


def _form(instrument: str) -> str:
    return "step" if instrument == PATH_STEP_INSTRUMENT else "global"


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if study.STUDY.slug in row.study_ids]


def _row(key: tuple[str, str, str]) -> VerdictEvidence:
    instrument, clock, method = key
    return next(
        row
        for row in _rows()
        if (row.instrument, row.rule) == (instrument, clock)
        and row.scope.methods == frozenset({method})
    )


def _alone(key: tuple[str, str, str]) -> VerdictEvidence:
    """The row with the cap on columns that this study earns without ``calibration-columns``.

    Its cells fitted main terms. ``test_calibration_columns_registry.py`` holds the wider cap of the
    two global rows in continuous time to the cells of that study.
    """
    row = _row(key)
    capped = row.scope.columns_squared_per_row_max is not None
    return replace(
        row,
        scope=replace(
            row.scope,
            columns_squared_per_row_max=COLUMNS**2 / row.scope.n_min if capped else None,
        ),
        studies=tuple(part for part in row.studies if part.study == study.STUDY.slug),
    )


@cache
def _records() -> pd.DataFrame:
    columns = [
        "record_cell",
        "record_replicate",
        *(
            f"record_{clock}_{field}"
            for clock in study.CLOCKS
            for field in ("global", "step", "fired")
        ),
    ]
    frame = read_row_columns(ARTIFACTS / "property-replicates.parquet", columns)
    return frame.drop_duplicates(["record_cell", "record_replicate"]).reset_index(drop=True)


def _shares(cell: str, clock: str) -> pd.Series:
    records = _records()
    return records.loc[records["record_cell"] == cell, f"record_{clock}_fired"]


def _configuration(cell: str, clock: str, instrument: str, share: float) -> FitConfiguration:
    """The configuration a fit of ``cell`` records for one clock, as the study declares it."""
    spec = study.CELLS[cell]
    continuous = study.is_ct(spec.law)
    return FitConfiguration(
        method="ContinuousLongitudinalTMLE" if continuous else "LTMLE",
        estimand_kind=PATH_STEP_KIND if instrument == PATH_STEP_INSTRUMENT else PATH_PIT_KIND,
        outcome_family="competing_risks" if continuous else "survival",
        treatment_kind="discrete",
        learners=("recorded by the study",),
        cross_fitting=f"folds={study.N_FOLDS}",
        inference=instrument,
        known_mechanism=False,
        n=spec.n,
        covariates_per_row=(CT_WIDTH if continuous else LD_WIDTH) / spec.n,
        # The visit clock has no global row, and a learner that hides a column counts none.
        fitted_columns=None
        if clock == "visit"
        else float("inf")
        if spec.wrong == clock
        else float(COLUMNS),
        min_event_count=None,
        clusters=None,
        arms=2,
        nodes=None if continuous else laws.K,
        # ``cells.csv`` predates these facts. LF1's refit below pins them.
        decisions=None if continuous else 1,
        survival_model=None if continuous else "hazard",
        procedure=None if continuous else "hazards by node",
        causes=2 if continuous else None,
        coarsened=True,
        observed_share=share,
        # The study declares no weights, and a path reading names no treatment plan.
        weighted=False,
        target=None,
    )


def _cells(key: tuple[str, str, str]) -> dict[str, CalibrationCell]:
    """The row's size and power cells, keyed ``cell/clock_form``, with shares and verdicts."""
    instrument, clock, _ = key
    reading = f"{clock}_{_form(instrument)}"
    cells: dict[str, CalibrationCell] = {}
    for cell, kind in zip(ROWS[key], ("size", "power"), strict=True):
        gate = GATES.loc[(GATES["cell"] == cell) & (GATES["reading"] == reading)].iloc[0]
        assert gate.role == kind
        shares = _shares(cell, clock)
        verdict: Literal["size", "power"] = "size" if kind == "size" else "power"
        cells[f"{cell}/{reading}"] = CalibrationCell(
            kind=verdict,
            passed=gate.verdict == "pass",
            configuration=_configuration(cell, clock, instrument, float(shares.mean())),
            observed_shares=(float(shares.min()), float(shares.max())),
        )
    return cells


def test_the_study_registers_the_declared_rows() -> None:
    assert len(_rows()) == len(ROWS)
    for key in ROWS:
        row = _row(key)
        assert row.rung == "L2" and not row.exact
        assert "no comparator" in row.theory


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_each_row_names_its_size_and_power_cells(key: tuple[str, str, str]) -> None:
    assert set(_alone(key).cells) == set(_cells(key))


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_each_row_lies_inside_its_passing_cells(key: tuple[str, str, str]) -> None:
    assert check_scope_containment(_alone(key), _cells(key)) == []


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_failed_cells_would_withdraw_the_row(key: tuple[str, str, str]) -> None:
    row = _alone(key)
    for kind in ("size", "power"):
        cells = {
            name: replace(cell, passed=False) if cell.kind == kind else cell
            for name, cell in _cells(key).items()
        }
        assert check_scope_containment(row, cells) == [
            f"{row.instrument}/{row.rule}: no passing {kind} cell"
        ]


@pytest.mark.parametrize(
    "axis, widened",
    [
        ("n_min", 1000),
        ("covariates_per_row_max", 0.004),
        ("covariates_squared_per_row_max", 0.025),
        ("columns_squared_per_row_max", 0.0246),
        ("cross_fitting", frozenset({"folds=10", "folds=5"})),
        ("methods", frozenset({"LTMLE", "ContinuousLongitudinalTMLE", "SurvivalCTMLE"})),
        ("outcome_families", frozenset({"survival", "competing_risks", "competing"})),
        ("observed_share_range", (0.05, 0.9)),
        ("observed_share_range", None),
        ("in_sample_adaptive", True),
        ("clusters_min", 200),
    ],
)
def test_a_wider_row_fails_containment(axis: str, widened: Any) -> None:
    for key in ROWS:
        row = _alone(key)
        wider = replace(row, scope=replace(row.scope, **{axis: widened}))
        assert check_scope_containment(wider, _cells(key)), (key, axis)


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_only_the_global_rows_cap_the_squares(key: tuple[str, str, str]) -> None:
    """X328, X344: at the smaller of the size and the power cells, which containment requires."""
    row = _alone(key)
    axes = {
        "covariates_squared_per_row_max": lambda fit: fit.covariates_per_row**2 * fit.n,
        "columns_squared_per_row_max": lambda fit: fit.fitted_columns**2 / fit.n,
    }
    for axis, square in axes.items():
        cap = getattr(row.scope, axis)
        if row.instrument != PATH_PIT_INSTRUMENT:
            # More nuisance error makes the per-step test on held-out rows reject less.
            assert cap is None
            continue
        squares: dict[str, list[float]] = {"size": [], "power": []}
        for name, cell in _cells(key).items():
            fit = cell.configuration
            squares[cell.kind].append(square(fit))
            # CF1 ran at n = 2,000, below the smallest n of these rows, so p / n refuses it too.
            refused = [text for text in row.scope.mismatches(fit) if "squared" in text]
            assert len(refused) == (2 if name.startswith("CF1/") else 0), name
        assert cap == pytest.approx(min(max(values) for values in squares.values()), rel=1e-9)
        raised = replace(row, scope=replace(row.scope, **{axis: 1.01 * cap}))
        assert check_scope_containment(raised, _cells(key))


@pytest.mark.parametrize(
    ("axis", "unmeasured"),
    [
        ("decisions", 6),
        ("horizons", 6),
        ("survival_models", "iterated_mean"),
        ("regimens", "static"),
        ("procedures", "pooled hazards"),
        ("targeting_schemes", "one_step"),
        ("weighted", True),
    ],
)
def test_a_row_dropped_or_widened_on_a_design_axis_fails_containment(
    axis: str, unmeasured: Any
) -> None:
    key = (PATH_PIT_INSTRUMENT, "survival", "LTMLE")
    row = _row(key)
    for scope in (None, getattr(row.scope, axis) | {unmeasured}):
        wider = replace(row, scope=replace(row.scope, **{axis: scope}))
        assert check_scope_containment(wider, _cells(key)), (axis, scope)


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_the_share_range_is_the_size_cells_rounded_outward(key: tuple[str, str, str]) -> None:
    scope = _row(key).scope
    shares = _shares(ROWS[key][0], key[1])
    assert scope.observed_share_range is not None
    low, high = scope.observed_share_range
    assert shares.min() - EVENT_SHARE_STEP < low <= shares.min()
    assert shares.max() <= high < shares.max() + EVENT_SHARE_STEP


def test_the_continuous_global_rows_start_at_their_power_cells_n() -> None:
    survival = _row((PATH_PIT_INSTRUMENT, "survival", "ContinuousLongitudinalTMLE"))
    censoring = _row((PATH_PIT_INSTRUMENT, "censoring", "ContinuousLongitudinalTMLE"))
    assert survival.scope.n_min == study.CELLS["CF5d"].n == 4000
    assert censoring.scope.n_min == study.CELLS["CF5c"].n == 8000
    # The visit clock's global reading has no misfit power cell (M2 is a code mutation).
    assert not [
        row for row in _rows() if row.instrument == PATH_PIT_INSTRUMENT and row.rule == "visit"
    ]


def test_the_study_level_gates_pass() -> None:
    # Gates no row names: the oracles, the mutations, the M4 controls and LC.
    level = GATES.loc[
        GATES["cell"].isin(
            ["LO1", "CO1", "CO2", "LC", "M1", "M2", "M3L", "M3C", *CONTROLS.values()]
        )
        & (GATES["role"] != "reading")
    ]
    assert len(level) == 4 + 6 + 6 + 2 + 1 + 1 + 2 + 3 + 10
    assert set(level["verdict"]) == {"pass"}
    assert set(GATES["verdict"]) <= {"pass", "reading"}


# ---- the sentences -------------------------------------------------------------------------------


def _rate(cell: str, reading: str) -> float:
    return float(GATES.set_index(["cell", "reading"])["rate"][cell, reading])


def _span(values: list[float]) -> str:
    low, high = f"{min(values):.3f}", f"{max(values):.3f}"
    return low if low == high else f"{low} to {high}"


def _percent(rate: float) -> str:
    return f"{100 * rate:.1f}".rstrip("0").rstrip(".") + "%"


@pytest.mark.parametrize("key", ROWS, ids=lambda key: "-".join(key))
def test_the_rows_state_the_measured_rates(key: tuple[str, str, str]) -> None:
    instrument, clock, _ = key
    size, power = ROWS[key]
    reading = f"{clock}_{_form(instrument)}"
    sentence = " ".join(_row(key).sentence.split())
    continuous = size == "CF1"
    oracles = ("CO1", "CO2") if continuous else ("LO1",)
    large = "L1CT" if continuous else "L1LD"
    assert f"rate of {_rate(size, reading):.3f} on the fitted" in sentence
    assert f"and {_span([_rate(cell, reading) for cell in oracles])} on the true" in sentence
    l1 = _rate(large, reading)
    assert (f"({l1:.3f} at n = 8,000)" if l1 else "at n = 8,000)") in sentence
    assert f"in {_percent(_rate(power, reading))} of fits" in sentence
    if power in CONTROLS:
        control = max(_rate(CONTROLS[power], r) for r in ("m4_baseline_p", "m4_permuted_p"))
        assert f"in at most {100 * control:.1f}%" in sentence
    low, high = _row(key).scope.observed_share_range or (0.0, 0.0)
    assert f"{round(100 * low)}% to {round(100 * high)}%" in sentence


# ---- refitted keys -------------------------------------------------------------------------------


def _key(cell: str, index: int = 0) -> tuple[Any, pd.Series]:
    spec = study.CELLS[cell]
    stream = study.STREAMS[cell]
    drawn = study.draw(spec.law, spec.n, study.sample_seed(stream, cell, index))
    seed = study.fit_seed(stream, cell, index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if study.is_ct(spec.law):
            estimator = study.ct_estimator(spec, seed)
            result = estimator.fit(drawn.frame, **laws.CT_COLUMNS)
        else:
            result = study.fit_ltmle(spec, drawn, seed)
    records = _records()
    recorded = records.loc[
        (records["record_cell"] == cell) & (records["record_replicate"] == index)
    ].iloc[0]
    return result, recorded


@pytest.fixture(scope="module")
def refits() -> dict[str, tuple[Any, pd.Series]]:
    return {cell: _key(cell) for cell in ("LF1", "LF5", "LF6", "LF7", "CF1")}


def _readings(result: Any) -> dict[str, Any]:
    pit, local = censored_pit(result), local_calibration(result)
    return {
        **{f"{clock}_global": reading for clock, reading in pit.items()},
        **{f"{clock}_step": reading for clock, reading in local.items()},
    }


def _licensed(cell: str) -> set[str]:
    method = "ContinuousLongitudinalTMLE" if cell == "CF1" else "LTMLE"
    return {
        f"{clock}_{_form(instrument)}"
        for (instrument, clock, row_method), (size, _) in ROWS.items()
        if row_method == method
        and size == cell
        and _row((instrument, clock, row_method)).scope.n_min <= study.CELLS[cell].n
    }


@pytest.mark.parametrize("cell", ["LF1", "LF5", "LF6", "LF7", "CF1"])
def test_a_refitted_key_reads_its_record(
    refits: dict[str, tuple[Any, pd.Series]], cell: str
) -> None:
    # The public readings of a refitted declared key: the p-values the run recorded, a verdict
    # with the row's sentence on the compositions the rows cover, and none elsewhere.
    result, recorded = refits[cell]
    licensed = _licensed(cell)
    for name, reading in _readings(result).items():
        expected = recorded[f"record_{name}"]
        if np.isnan(expected):
            assert reading.p_value is None, (cell, name)
            continue
        assert reading.p_value == pytest.approx(float(expected), rel=1e-9, abs=1e-12), (cell, name)
        if name in licensed:
            assert reading.passed is (False if reading.p_value < 0.05 else None), (cell, name)
            assert reading.scope_sentence and "Measured" in reading.scope_sentence
        else:
            assert reading.passed is None, (cell, name)
            assert reading.scope_sentence is None
            assert reading.reason, (cell, name)


@pytest.mark.parametrize("cell", ["LF1", "CF1"])
def test_the_declared_configuration_is_the_fits(
    refits: dict[str, tuple[Any, pd.Series]], cell: str
) -> None:
    result, recorded = refits[cell]
    clocks = survival_diagnostics._path_clocks(result)
    for clock, value in clocks.items():
        if isinstance(value, str):
            continue
        for instrument in (PATH_PIT_INSTRUMENT, PATH_STEP_INSTRUMENT):
            fit = path_calibration_configuration(
                result, value, step=instrument == PATH_STEP_INSTRUMENT
            )
            share = float(recorded[f"record_{clock}_fired"])
            assert fit.observed_share == pytest.approx(share, abs=1e-12)
            declared = _configuration(cell, clock, instrument, share)
            assert replace(fit, learners=declared.learners) == declared, (cell, clock)


def test_the_uncovered_compositions_read_descriptive(
    refits: dict[str, tuple[Any, pd.Series]],
) -> None:
    # Competing risks (LF5), SurvivalCTMLE (LF6) and an end-of-study outcome (LF7): measured
    # sizes, no power cell, so no row covers them.
    result, _ = refits["LF5"]
    clock = survival_diagnostics._path_clocks(result)["survival"]
    assert path_calibration_configuration(result, clock, step=False).outcome_family == "competing"
    result, _ = refits["LF6"]
    clock = survival_diagnostics._path_clocks(result)["survival"]
    assert path_calibration_configuration(result, clock, step=False).method == "SurvivalCTMLE"
    result, _ = refits["LF7"]
    clock = survival_diagnostics._path_clocks(result)["censoring"]
    assert path_calibration_configuration(result, clock, step=False).method == "LTMLE:iterated_mean"
    # A clustered or weighted fit, or one whose censoring is declared, stays outside every row.
    result, _ = refits["LF1"]
    clock = survival_diagnostics._path_clocks(result)["survival"]
    fit = path_calibration_configuration(result, clock, step=False)
    for other in (
        replace(fit, clusters=200),
        replace(fit, weighted=True),
        replace(fit, known_mechanism=True),
        replace(fit, nodes=7),
        replace(fit, method="LTMLE:sdr"),
    ):
        assert not resolve(PATH_PIT_INSTRUMENT, "survival", other).licensed, other


def test_a_treatment_decided_at_every_node_reads_descriptive() -> None:
    spec = study.CELLS["LF1"]
    drawn = study.draw(spec.law, 600, 11)
    frame = drawn.frame.copy()
    columns = dict(drawn.columns)
    for k in range(1, laws.K + 1):
        # A node after the unit left is missing, as its covariate is.
        frame[f"A{k}"] = frame["A"].where(frame[f"L{k}"].notna()) if k > 1 else frame["A"]
    columns["treatment"] = [f"A{k}" for k in range(1, laws.K + 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.ltmle(spec, 3).fit(frame, **columns)
    for reading in _readings(result).values():
        assert reading.passed is None
        assert survival_diagnostics.PATH_DECIDED_TEXT in (reading.reason or "")


def test_an_explicit_regressor_prints_no_verdict(
    refits: dict[str, tuple[Any, pd.Series]],
) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    result, _ = refits["LF1"]
    for reading in local_calibration(result, regressor=HistGradientBoostingRegressor()).values():
        assert reading.passed is None
        assert reading.scope_sentence is None


# ---- the hand-written numbers of the docs ---------------------------------------------------------

DOCS = Path(__file__).resolve().parents[2] / "docs" / "technical-reference"


def _flat(path: Path) -> str:
    return " ".join(path.read_text().split())


def test_the_pages_state_the_committed_rates() -> None:
    """The method-evidence page, the grid row and the technical references quote ``gates.csv``:
    the size, oracle, power, control and cluster rates written by hand there are the run's, at
    the digits printed, in the phrases that name them."""
    page = _flat(DOCS / "method-evidence" / "longitudinal-calibration.md")
    grid = next(
        line
        for line in (DOCS / "method-evidence" / "validation-grid.md").read_text().splitlines()
        if "(longitudinal-calibration.md)" in line
    )
    gated = GATES.loc[GATES["role"] != "reading"]
    size = gated.loc[gated["role"] == "size"]
    fitted = size.loc[size["cell"].isin(["LF1", "LF5", "LF6", "LF7", "CF1"])]
    oracle = size.loc[size["cell"].isin(["LO1", "CO1", "CO2"])]
    power = gated.loc[(gated["role"] == "power") & ~gated["cell"].str.startswith("M")]
    control = gated.loc[gated["role"] == "control"]
    assert len(gated) == 62 and "62/62 gated cells pass" in grid
    assert f"{len(size)} size cells" in grid and f"{len(power)} power cells" in grid
    assert f"fitted-hazard rates at most {fitted['rate'].max():.3f}" in grid
    assert f"true-hazard rates {_span(list(oracle['rate']))}" in grid
    assert f"in {_span(list(power['rate']))} of fits" in grid
    assert f"reject at most {control['rate'].max():.3f}" in grid
    global_size = fitted.loc[fitted["reading"].str.endswith("global"), "rate"].max()
    step_size = fitted.loc[fitted["reading"].str.endswith("step"), "rate"].max()
    assert f"at most {global_size:.3f} (global) and {step_size:.3f} (per-step)" in page
    assert (
        f"in {_rate('LF2', 'survival_step'):.3f} of fits (the event hazard, LF2) and "
        f"{_rate('LF3', 'censoring_step'):.3f} (the retention, LF3)" in page
    )
    assert (
        f"in {_rate('CF2', 'survival_step'):.3f} (death), {_rate('CF3', 'censoring_step'):.3f} "
        f"(censoring) and {_rate('CF4', 'visit_step'):.3f} (visits)" in page
    )
    assert (
        f"in {_rate('LF4h', 'survival_global'):.3f} (event hazard) and "
        f"{_rate('LF4c', 'censoring_global'):.3f} (retention)" in page
    )
    assert f"in {_rate('CF5d', 'survival_global'):.3f} of fits at $n = 4000$" in page
    assert f"{_rate('CF5c', 'censoring_global'):.3f} at $n = 8000$" in page
    assert f"0.011 to {control['rate'].max():.3f} (M4)" in page
    assert f"{control['rate'].min():.3f} to" in page
    assert (
        f"reject in {_rate('LC', 'survival_global'):.4f} (global) and "
        f"{_rate('LC', 'survival_step'):.4f} (per-step)" in page
    )
    assert f"unit sums reject in {_rate('LC', 'survival_global_unit'):.3f}" in page
    assert f"reject in {_rate('LC', 'survival_step_unit'):.3f} on the per-step" in page
    l1 = GATES.loc[GATES["cell"].isin(["L1LD", "L1CT"]) & (GATES["reading"] != "cap_below_visits")]
    assert f"read at most {l1['rate'].max():.3f} on 500 fits" in page
    for key in ROWS:
        low, high = _row(key).scope.observed_share_range or (0.0, 0.0)
        assert f"{low:g} to {high:g}" in page, key


def _small_ld(**changes: Any) -> Any:
    """A small LD fit (n = 600) of LF1's form, with ``changes`` to the frame's keywords."""
    spec = study.CELLS["LF1"]
    drawn = study.draw(spec.law, 600, 23)
    frame = drawn.frame.copy()
    columns = dict(drawn.columns)
    if changes.pop("uncensored_first", False):
        frame = frame.loc[frame["C1"] == 1].reset_index(drop=True)
    if changes.pop("weighted", False):
        frame["w"] = np.random.default_rng(5).uniform(0.5, 1.5, len(frame))
        columns["weights"] = "w"
    if changes.pop("clustered", False):
        frame["cluster"] = np.arange(len(frame)) // 5
        columns["id"] = "cluster"
    assert not changes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.ltmle(spec, 3).fit(frame, **columns)


def _fit_axes(result: Any, clock: str) -> FitConfiguration:
    value = survival_diagnostics._path_clocks(result)[clock]
    return path_calibration_configuration(result, value, step=False)


def test_the_builder_reads_weights_clusters_and_constant_nodes() -> None:
    # Witnesses through real fits: the configuration builder's weight and cluster axes, and a node
    # with no censoring in the data, which the fit records itself and which declares nothing.
    plain = _fit_axes(_small_ld(), "survival")
    assert not plain.weighted and plain.clusters is None and not plain.known_mechanism
    assert _fit_axes(_small_ld(weighted=True), "survival").weighted
    assert _fit_axes(_small_ld(clustered=True), "survival").clusters == 120
    constant = _small_ld(uncensored_first=True)
    assert 1 in tuple(constant.mechanism.no_censoring_nodes)
    for clock in ("survival", "censoring"):
        fit = _fit_axes(constant, clock)
        assert not fit.known_mechanism, clock
        # At LF1's n and width the same axes are covered: the constant node withdraws nothing.
        scaled = replace(
            fit, n=2000, covariates_per_row=LD_WIDTH / 2000, observed_share=_mid(clock)
        )
        assert resolve(PATH_PIT_INSTRUMENT, clock, scaled).licensed, clock


def _mid(clock: str) -> float:
    low, high = _row((PATH_PIT_INSTRUMENT, clock, "LTMLE")).scope.observed_share_range or (0, 0)
    return (low + high) / 2


def test_a_visit_cap_below_the_visits_reads_descriptive(
    refits: dict[str, tuple[Any, pd.Series]],
) -> None:
    result, _ = refits["CF1"]
    assert int(np.max(result.data.visit_index)) <= int(result.record.clocks.cap)
    short = replace(result.record.clocks, cap=int(np.max(result.data.visit_index)) - 1)
    standin = SimpleNamespace(
        assessment_family=result.assessment_family,
        data=result.data,
        estimator=result.estimator,
        record=SimpleNamespace(clocks=short),
    )
    clock = survival_diagnostics._path_clocks(result)["survival"]
    licensed, text = survival_diagnostics._path_licence(standin, "survival", clock, step=True)
    assert not licensed and text == survival_diagnostics.PATH_CAP_TEXT
    licensed, _ = survival_diagnostics._path_licence(result, "survival", clock, step=True)
    assert licensed


def test_the_page_states_the_remaining_rates() -> None:
    page = _flat(DOCS / "method-evidence" / "longitudinal-calibration.md")
    gated = GATES.loc[GATES["role"] != "reading"]
    # The global reading on each per-step power cell's own clock.
    same_clock = [
        _rate(cell, f"{clock}_global")
        for cell, clock in (
            ("LF2", "survival"),
            ("LF3", "censoring"),
            ("CF2", "survival"),
            ("CF3", "censoring"),
            ("CF4", "visit"),
        )
    ]
    assert f"at most {max(same_clock):.3f} on the same clock" in page
    mutations = gated.loc[gated["cell"].isin(["M1", "M2", "M3L", "M3C"])]
    assert set(mutations["replicates"]) == {3000}
    assert f"at least {int(mutations['rejections'].min()):,} of 3,000 draws" in page
    others = gated.loc[gated["cell"].isin(["LF5", "LF6", "LF7"]) & (gated["role"] == "size")]
    low, high = others["rate"].min(), others["rate"].max()
    assert f"at {low:.4f} to {high:.3f}" in page
    assert f"its size passed ({_rate('CF1', 'visit_global'):.3f} on CF1)" in page
    primary = pd.read_csv(ARTIFACTS / "performance-tests.csv").iloc[0]
    assert (
        f"bias ${primary['bias']:.4f}$, coverage {primary['coverage']:.3f} and SE ratio "
        f"{primary['se_ratio']:.3f}" in page
    )
    records = _records()
    for cell, clock, key in (
        ("LF4h", "survival", "LF1"),
        ("LF4c", "censoring", "LF1"),
        ("CF5c", "censoring", "CF1"),
        ("LF2", "survival", "LF1"),
        ("CF5d", "survival", "CF1"),
        ("CF3", "censoring", "CF1"),
    ):
        shares = records.loc[records["record_cell"] == cell, f"record_{clock}_fired"]
        method = "ContinuousLongitudinalTMLE" if key == "CF1" else "LTMLE"
        low, high = _row((PATH_STEP_INSTRUMENT, clock, method)).scope.observed_share_range or (0, 0)
        outside = float(((shares < low) | (shares > high)).mean())
        if outside == 1.0:
            assert f"({shares.min():.4g} to {shares.max():.4g})" in page, cell
        else:
            assert f"{round(100 * outside)}% of {cell}'s" in page, cell
